"""
Context builder module.
Combines short-term and long-term context for  LLM queries.
"""

from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional
import logging

from app.context.short_term import ShortTermMemory, short_term_memory
from app.context.long_term import LongTermMemory, long_term_memory
from app.schemas import ProcessedFrame, ObjectPresence

logger = logging.getLogger(__name__)


class ContextBuilder:
    """
    Builds unified context from short-term and long-term memory.
    Provides context for rule evaluation and LLM agent queries.
    """
    
    def __init__(
        self,
        short_term: Optional[ShortTermMemory] = None,
        long_term: Optional[LongTermMemory] = None
    ):
        """
        Initialize context builder.
        
        Args:
            short_term: Short-term memory instance
            long_term: Long-term memory instance
        """
        self.short_term = short_term or short_term_memory
        self.long_term = long_term or long_term_memory
        
        logger.info("Context builder initialized")
    
    def update_context_from_frame(self, frame: ProcessedFrame):
        """
        Update context when a new frame is processed.
        
        Args:
            frame: Processed frame with detections
        """
        # Update short-term memory for each detected object
        for obj_type in frame.objects:
            self.short_term.update_presence(
                zone=frame.zone,
                object_type=obj_type,
                timestamp=frame.timestamp,
                frame_id=frame.frame_id
            )
        
        # Record vehicle appearances in long-term memory
        vehicle_types = {'car', 'truck', 'bus', 'motorcycle', 'bicycle'}
        for obj_type in frame.objects:
            if obj_type in vehicle_types:
                self.long_term.record_vehicle_appearance(
                    drone_id=frame.drone_id,
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    zone=frame.zone,
                    vehicle_type=obj_type,
                    image_path=frame.image_path
                )
        
        # Cleanup stale data periodically
        self._cleanup_stale_context(frame.timestamp)
    
    def _cleanup_stale_context(self, current_time: datetime):
        """Cleanup old short-term data."""
        # Clear stale presence for objects not seen recently
        for zone in self.short_term.get_all_zones():
            for obj_type in self.short_term.get_active_objects_in_zone(zone):
                self.short_term.clear_stale_presence(
                    zone=zone,
                    object_type=obj_type,
                    max_gap_seconds=120.0,  # 2 minutes
                    current_time=current_time
                )
    
    def get_context_for_zone(self, zone: str, current_time: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Get comprehensive context for a specific zone.
        
        Args:
            zone: Zone name
            current_time: Current time
            
        Returns:
            Context dictionary
        """
        current = current_time or datetime.now(timezone.utc)
        
        # Get short-term context
        zone_context = self.short_term.get_zone_context(zone)
        
        short_term_data = {}
        if zone_context:
            for obj_type, presence in zone_context.objects.items():
                duration_mins = self.short_term.get_presence_minutes(zone, obj_type)
                is_continuous = self.short_term.is_continuously_present(
                    zone, obj_type, current_time=current
                )
                
                short_term_data[obj_type] = {
                    "first_seen": presence.first_seen.isoformat(),
                    "last_seen": presence.last_seen.isoformat(),
                    "duration_minutes": round(duration_mins, 2),
                    "is_continuous": is_continuous,
                    "detection_count": presence.count
                }
        
        # Get long-term activity summary
        long_term_data = self.long_term.get_zone_activity_summary(zone, hours=24)
        
        return {
            "zone": zone,
            "current_time": current.isoformat(),
            "short_term": {
                "active_objects": short_term_data,
                "retention_hours": self.short_term.retention_hours
            },
            "long_term": long_term_data
        }
    
    def get_context_for_rules(self, zone: str, current_time: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Get context optimized for rule evaluation.
        
        Args:
            zone: Zone name
            current_time: Current time
            
        Returns:
            Context for rule engine
        """
        current = current_time or datetime.now(timezone.utc)
        
        context = {
            "zone": zone,
            "timestamp": current,
            "persons": {},
            "vehicles": {}
        }
        
        # Check person presence
        person_presence = self.short_term.get_presence(zone, "person")
        if person_presence:
            duration = self.short_term.get_presence_minutes(zone, "person")
            is_continuous = self.short_term.is_continuously_present(
                zone, "person", current_time=current
            )
            
            context["persons"] = {
                "present": True,
                "first_seen": person_presence.first_seen,
                "last_seen": person_presence.last_seen,
                "duration_minutes": duration,
                "is_continuous": is_continuous,
                "frame_ids": person_presence.frame_ids[-10:]
            }
        else:
            context["persons"] = {"present": False}
        
        # Check vehicle presence
        vehicle_types = ['car', 'truck', 'bus', 'motorcycle']
        for v_type in vehicle_types:
            presence = self.short_term.get_presence(zone, v_type)
            if presence:
                context["vehicles"][v_type] = {
                    "present": True,
                    "first_seen": presence.first_seen,
                    "last_seen": presence.last_seen,
                    "frame_ids": presence.frame_ids[-5:]
                }
        
        return context
    
    def get_context_for_llm(self, drone_id: str, current_time: Optional[datetime] = None) -> str:
        """
        Get human-readable context summary for LLM agent.
        
        Args:
            drone_id: Drone identifier
            current_time: Current simulation time
            
        Returns:
            Text context for LLM
        """
        current = current_time or datetime.now(timezone.utc)
        
        lines = [
            f"=== Security Monitoring Context ===",
            f"Drone: {drone_id}",
            f"Time: {current.strftime('%Y-%m-%d %H:%M:%S UTC')}",
            ""
        ]
        
        # Short-term activity
        lines.append("--- Current Activity (Last 3 Hours) ---")
        snapshot = self.short_term.get_context_snapshot()
        
        if not snapshot.zones:
            lines.append("No recent activity detected.")
        else:
            for zone_name, zone_ctx in snapshot.zones.items():
                lines.append(f"\n[{zone_name}]")
                for obj_type, presence in zone_ctx.objects.items():
                    duration = (presence.last_seen - presence.first_seen).total_seconds() / 60
                    lines.append(
                        f"  - {obj_type}: "
                        f"first seen {presence.first_seen.strftime('%H:%M:%S')}, "
                        f"last seen {presence.last_seen.strftime('%H:%M:%S')} "
                        f"({duration:.1f} min, {presence.count} detections)"
                    )
        
        # Long-term summary
        lines.append("\n--- 24-Hour Summary ---")
        summary = self.long_term.get_daily_summary(drone_id)
        
        lines.append(f"Total events: {summary['total_events']}")
        if summary['events_by_type']:
            lines.append("Events by type:")
            for event_type, count in summary['events_by_type'].items():
                lines.append(f"  - {event_type}: {count}")
        
        lines.append(f"\nTotal vehicle appearances: {summary['total_vehicle_appearances']}")
        if summary['vehicles_by_type']:
            lines.append("Vehicles by type:")
            for v_type, count in summary['vehicles_by_type'].items():
                lines.append(f"  - {v_type}: {count}")
        
        return "\n".join(lines)
    
    def get_loitering_candidates(
        self,
        threshold_minutes: float = 3.0,
        current_time: Optional[datetime] = None
    ) -> List[Dict[str, Any]]:
        """
        Get zones where persons may be loitering.
        
        Args:
            threshold_minutes: Minimum presence time to consider
            current_time: Current time
            
        Returns:
            List of potential loitering situations
        """
        current = current_time or datetime.now(timezone.utc)
        candidates = []
        
        for zone in self.short_term.get_all_zones():
            presence = self.short_term.get_presence(zone, "person")
            if not presence:
                continue
            
            duration = self.short_term.get_presence_minutes(zone, "person")
            is_continuous = self.short_term.is_continuously_present(
                zone, "person", current_time=current
            )
            
            if duration >= threshold_minutes and is_continuous:
                candidates.append({
                    "zone": zone,
                    "duration_minutes": duration,
                    "first_seen": presence.first_seen,
                    "last_seen": presence.last_seen,
                    "frame_ids": presence.frame_ids[-10:]
                })
        
        return candidates
    
    def get_repeated_vehicles(
        self,
        drone_id: str,
        min_appearances: int = 2,
        hours: int = 24
    ) -> List[Dict[str, Any]]:
        """
        Get vehicle types that have appeared multiple times.
        
        Args:
            drone_id: Drone identifier
            min_appearances: Minimum appearances
            hours: Time window
            
        Returns:
            List of repeated vehicle info
        """
        repeated = []
        vehicle_types = ['car', 'truck', 'bus', 'motorcycle']
        
        for v_type in vehicle_types:
            appearances = self.long_term.get_vehicle_appearances(
                drone_id=drone_id,
                vehicle_type=v_type,
                hours=hours
            )
            
            if len(appearances) >= min_appearances:
                repeated.append({
                    "vehicle_type": v_type,
                    "appearance_count": len(appearances),
                    "appearances": [
                        {
                            "timestamp": a.timestamp.isoformat(),
                            "zone": a.zone,
                            "frame_id": a.frame_id
                        }
                        for a in appearances[:10]  # Limit to 10 most recent
                    ]
                })
        
        return repeated
    
    def reset(self):
        """Reset all context."""
        self.short_term.reset()
        logger.info("Context reset")


# Global context builder instance
context_builder = ContextBuilder()


def create_context_builder(
    short_term: Optional[ShortTermMemory] = None,
    long_term: Optional[LongTermMemory] = None,
    simulated: bool = False
) -> ContextBuilder:
    """
    Factory function to create a ContextBuilder instance.
    
    Args:
        short_term: Short-term memory instance
        long_term: Long-term memory instance
        simulated: If True, uses default instances (same behavior)
        
    Returns:
        ContextBuilder instance
    """
    return ContextBuilder(short_term=short_term, long_term=long_term)
