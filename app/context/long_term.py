"""
Long-term context management module.
Handles persistent storage of events and vehicle appearances (24 hours).
Uses PostgreSQL for storage.
"""

from datetime import datetime, timedelta, timezone
from typing import List, Optional, Dict, Any
import logging

from app.schemas import VehicleAppearance, SecurityEvent, Severity
from app.storage.postgres import get_db_manager

logger = logging.getLogger(__name__)


class LongTermMemory:
    """
    Long-term context manager using PostgreSQL.
    Tracks vehicle appearances and events for the last 24 hours.
    """
    
    def __init__(self, retention_hours: int = 24):
        """
        Initialize long-term memory.
        
        Args:
            retention_hours: How long to retain data (default: 24 hours)
        """
        self.retention_hours = retention_hours
        self._db = None  # Lazy initialization
        
        logger.info(f"Long-term memory initialized (retention: {retention_hours}h)")
    
    @property
    def db(self):
        """Lazy load database manager."""
        if self._db is None:
            self._db = get_db_manager()
        return self._db
    
    # ==================== Vehicle Tracking ====================
    
    def record_vehicle_appearance(
        self,
        drone_id: str,
        frame_id: str,
        timestamp: datetime,
        zone: str,
        vehicle_type: str,
        embedding_id: Optional[str] = None,
        image_path: Optional[str] = None
    ) -> bool:
        """
        Record a vehicle appearance.
        
        Args:
            drone_id: Drone identifier
            frame_id: Frame where vehicle was detected
            timestamp: Detection timestamp
            zone: Zone where detected
            vehicle_type: Type of vehicle
            embedding_id: Optional CLIP embedding ID
            image_path: Optional path to cropped vehicle image
            
        Returns:
            True if successful
        """
        appearance = VehicleAppearance(
            drone_id=drone_id,
            frame_id=frame_id,
            timestamp=timestamp,
            zone=zone,
            vehicle_type=vehicle_type,
            embedding_id=embedding_id,
            image_path=image_path
        )
        
        return self.db.save_vehicle_appearance(appearance)
    
    def get_vehicle_appearances(
        self,
        drone_id: str,
        vehicle_type: Optional[str] = None,
        hours: Optional[int] = None
    ) -> List[VehicleAppearance]:
        """
        Get vehicle appearances within retention period.
        
        Args:
            drone_id: Drone identifier
            vehicle_type: Optional filter by vehicle type
            hours: Optional override for time window
            
        Returns:
            List of vehicle appearances
        """
        return self.db.get_vehicle_appearances(
            drone_id=drone_id,
            vehicle_type=vehicle_type,
            hours=hours or self.retention_hours
        )
    
    def count_vehicle_type_appearances(
        self,
        drone_id: str,
        vehicle_type: str,
        hours: Optional[int] = None
    ) -> int:
        """
        Count how many times a vehicle type has appeared.
        
        Args:
            drone_id: Drone identifier
            vehicle_type: Vehicle type to count
            hours: Time window in hours
            
        Returns:
            Number of appearances
        """
        appearances = self.get_vehicle_appearances(
            drone_id=drone_id,
            vehicle_type=vehicle_type,
            hours=hours
        )
        return len(appearances)
    
    def get_similar_vehicle_appearances(
        self,
        drone_id: str,
        vehicle_type: str,
        embedding_id: str,
        hours: Optional[int] = None
    ) -> List[VehicleAppearance]:
        """
        Get appearances of vehicles with stored embeddings.
        For use with CLIP similarity checking.
        
        Args:
            drone_id: Drone identifier
            vehicle_type: Vehicle type
            embedding_id: Current vehicle's embedding ID to exclude
            hours: Time window
            
        Returns:
            List of appearances with embeddings
        """
        appearances = self.get_vehicle_appearances(
            drone_id=drone_id,
            vehicle_type=vehicle_type,
            hours=hours
        )
        
        # Filter to those with embeddings, excluding current
        return [
            a for a in appearances
            if a.embedding_id and a.embedding_id != embedding_id
        ]
    
    # ==================== Event Tracking ====================
    
    def record_event(
        self,
        event_type: str,
        drone_id: str,
        timestamp: datetime,
        zone: str,
        description: str,
        severity: Severity = Severity.LOW,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Record a security event."""
        import uuid
        
        event = SecurityEvent(
            event_id=f"event_{uuid.uuid4().hex[:12]}",
            event_type=event_type,
            drone_id=drone_id,
            timestamp=timestamp,
            zone=zone,
            description=description,
            severity=severity,
            metadata=metadata or {}
        )
        
        try:
            success = self.db.save_event(event)
            if success:
                logger.info(f"💾 Saved event to DB: {event.event_id} - {event_type}")
            return success
        except Exception as e:
            logger.error(f"❌ Failed to save event: {e}", exc_info=True)
            return False


    
    def get_events(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        event_type: Optional[str] = None
    ) -> List[SecurityEvent]:
        """
        Get events within a time range.
        
        Args:
            start_time: Range start (defaults to retention_hours ago)
            end_time: Range end (defaults to now)
            event_type: Optional event type filter
            
        Returns:
            List of events
        """
        end = end_time or datetime.now(timezone.utc)
        start = start_time or (end - timedelta(hours=self.retention_hours))
        
        return self.db.get_events_by_time(
            start_time=start,
            end_time=end,
            event_type=event_type
        )
    
    def count_events_by_type(
        self,
        event_type: str,
        hours: Optional[int] = None
    ) -> int:
        """
        Count events of a specific type.
        
        Args:
            event_type: Event type
            hours: Time window
            
        Returns:
            Number of events
        """
        end = datetime.now(timezone.utc)
        start = end - timedelta(hours=hours or self.retention_hours)
        
        events = self.get_events(
            start_time=start,
            end_time=end,
            event_type=event_type
        )
        
        return len(events)
    
    # ==================== Queries ====================
    
    def get_zone_activity_summary(
        self,
        zone: str,
        hours: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Get activity summary for a zone.
        
        Args:
            zone: Zone name
            hours: Time window
            
        Returns:
            Summary dictionary
        """
        end = datetime.now(timezone.utc)
        start = end - timedelta(hours=hours or self.retention_hours)
        
        # Get frames in zone
        frames = self.db.get_frames_by_zone(zone, limit=1000)
        
        # Filter by time
        recent_frames = [
            f for f in frames
            if f.timestamp >= start and f.timestamp <= end
        ]
        
        # Count objects
        object_counts: Dict[str, int] = {}
        for frame in recent_frames:
            for obj in frame.objects:
                object_counts[obj] = object_counts.get(obj, 0) + 1
        
        return {
            "zone": zone,
            "time_window_hours": hours or self.retention_hours,
            "frame_count": len(recent_frames),
            "object_counts": object_counts,
            "start_time": start.isoformat(),
            "end_time": end.isoformat()
        }
    
    def has_repeated_vehicle(
        self,
        drone_id: str,
        vehicle_type: str,
        min_appearances: int = 2,
        hours: Optional[int] = None
    ) -> bool:
        """
        Check if a vehicle type has appeared multiple times.
        
        Args:
            drone_id: Drone identifier
            vehicle_type: Vehicle type
            min_appearances: Minimum appearances to consider repeated
            hours: Time window
            
        Returns:
            True if repeated
        """
        count = self.count_vehicle_type_appearances(
            drone_id=drone_id,
            vehicle_type=vehicle_type,
            hours=hours
        )
        return count >= min_appearances
    
    def get_daily_summary(self, drone_id: str) -> Dict[str, Any]:
        """
        Get 24-hour activity summary.
        
        Args:
            drone_id: Drone identifier
            
        Returns:
            Summary dictionary
        """
        end = datetime.now(timezone.utc)
        start = end - timedelta(hours=24)
        
        # Get all events
        events = self.get_events(start_time=start, end_time=end)
        
        # Get vehicle appearances
        vehicles = self.get_vehicle_appearances(drone_id=drone_id, hours=24)
        
        # Group events by type
        events_by_type: Dict[str, int] = {}
        for event in events:
            events_by_type[event.event_type] = events_by_type.get(event.event_type, 0) + 1
        
        # Group vehicles by type
        vehicles_by_type: Dict[str, int] = {}
        for v in vehicles:
            vehicles_by_type[v.vehicle_type] = vehicles_by_type.get(v.vehicle_type, 0) + 1
        
        return {
            "drone_id": drone_id,
            "period_start": start.isoformat(),
            "period_end": end.isoformat(),
            "total_events": len(events),
            "events_by_type": events_by_type,
            "total_vehicle_appearances": len(vehicles),
            "vehicles_by_type": vehicles_by_type
        }
    
    def cleanup_old_data(self):
        """
        Archive or delete data older than retention period.
        This is a placeholder - actual implementation would move
        data to archive tables or external storage.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(hours=self.retention_hours)
        logger.info(f"Cleanup triggered for data before {cutoff}")
        # TODO: Implement actual cleanup/archival logic


# Global long-term memory instance
long_term_memory = LongTermMemory()
