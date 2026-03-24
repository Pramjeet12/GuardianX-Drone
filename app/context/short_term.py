"""
Short-term context management module.
Handles in-memory tracking of recent object presence by zone (last 3 hours).
"""

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Set
from collections import defaultdict
import logging
from threading import Lock

from app.schemas import ObjectPresence, ZoneContext, ShortTermContext

logger = logging.getLogger(__name__)


class ShortTermMemory:
    """
    In-memory short-term context manager.
    Tracks object presence by zone for the last 3 hours.
    Used for loitering detection and real-time alerts.
    """
    
    def __init__(self, retention_hours: float = 3.0):
        """
        Initialize short-term memory.
        
        Args:
            retention_hours: How long to keep data (default: 3 hours)
        """
        self.retention_hours = retention_hours
        self._lock = Lock()
        
        # Zone -> ObjectType -> ObjectPresence
        self._zones: Dict[str, Dict[str, ObjectPresence]] = defaultdict(dict)
        
        # Track when the context was created and last updated
        self._start_time = datetime.now(timezone.utc)
        self._last_updated = datetime.now(timezone.utc)
        
        logger.info(f"Short-term memory initialized (retention: {retention_hours}h)")
    
    def update_presence(
        self,
        zone: str,
        object_type: str,
        timestamp: datetime,
        frame_id: str
    ) -> ObjectPresence:
        """
        Update object presence in a zone.
        
        Args:
            zone: Zone name
            object_type: Type of object (person, truck, etc.)
            timestamp: Detection timestamp
            frame_id: Frame where object was detected
            
        Returns:
            Updated ObjectPresence
        """
        with self._lock:
            # Get or create presence record
            if object_type in self._zones[zone]:
                presence = self._zones[zone][object_type]
                presence.last_seen = timestamp
                presence.count += 1
                
                # Add frame_id if not already tracked
                if frame_id not in presence.frame_ids:
                    presence.frame_ids.append(frame_id)
                    # Keep only last 100 frame IDs
                    if len(presence.frame_ids) > 100:
                        presence.frame_ids = presence.frame_ids[-100:]
            else:
                presence = ObjectPresence(
                    object_type=object_type,
                    first_seen=timestamp,
                    last_seen=timestamp,
                    frame_ids=[frame_id],
                    count=1
                )
                self._zones[zone][object_type] = presence
            
            self._last_updated = timestamp
            
            logger.debug(f"Updated presence: {object_type} at {zone}")
            
            return presence
    
    def get_presence(self, zone: str, object_type: str) -> Optional[ObjectPresence]:
        """
        Get current presence record for an object in a zone.
        
        Args:
            zone: Zone name
            object_type: Object type
            
        Returns:
            ObjectPresence or None if not found
        """
        with self._lock:
            if zone in self._zones and object_type in self._zones[zone]:
                return self._zones[zone][object_type]
            return None
    
    def get_zone_context(self, zone: str) -> Optional[ZoneContext]:
        """
        Get full context for a zone.
        
        Args:
            zone: Zone name
            
        Returns:
            ZoneContext or None
        """
        with self._lock:
            if zone not in self._zones:
                return None
            
            return ZoneContext(
                zone=zone,
                objects=dict(self._zones[zone]),
                last_updated=self._last_updated
            )
    
    def get_all_zones(self) -> List[str]:
        """Get list of all zones with activity."""
        with self._lock:
            return list(self._zones.keys())
    
    def get_presence_duration(
        self,
        zone: str,
        object_type: str
    ) -> Optional[timedelta]:
        """
        Get how long an object has been present in a zone.
        
        Args:
            zone: Zone name
            object_type: Object type
            
        Returns:
            Duration or None if not present
        """
        presence = self.get_presence(zone, object_type)
        if presence:
            return presence.last_seen - presence.first_seen
        return None
    
    def get_presence_minutes(
        self,
        zone: str,
        object_type: str
    ) -> float:
        """
        Get presence duration in minutes.
        
        Args:
            zone: Zone name
            object_type: Object type
            
        Returns:
            Duration in minutes (0 if not present)
        """
        duration = self.get_presence_duration(zone, object_type)
        if duration:
            return duration.total_seconds() / 60
        return 0.0
    
    def is_continuously_present(
        self,
        zone: str,
        object_type: str,
        gap_threshold_seconds: float = 60.0,
        current_time: Optional[datetime] = None
    ) -> bool:
        """
        Check if an object has been continuously present.
        
        Args:
            zone: Zone name
            object_type: Object type
            gap_threshold_seconds: Max gap to consider continuous
            current_time: Current time (uses now if not provided)
            
        Returns:
            True if continuously present
        """
        presence = self.get_presence(zone, object_type)
        if not presence:
            return False
        
        current = current_time or datetime.now(timezone.utc)
        time_since_last_seen = (current - presence.last_seen).total_seconds()
        
        # If we haven't seen the object recently, it's not continuous
        return time_since_last_seen <= gap_threshold_seconds
    
    def clear_stale_presence(
        self,
        zone: str,
        object_type: str,
        max_gap_seconds: float = 120.0,
        current_time: Optional[datetime] = None
    ) -> bool:
        """
        Clear presence if object hasn't been seen recently.
        
        Args:
            zone: Zone name
            object_type: Object type
            max_gap_seconds: Max time gap before clearing
            current_time: Current time
            
        Returns:
            True if presence was cleared
        """
        with self._lock:
            presence = self._zones.get(zone, {}).get(object_type)
            if not presence:
                return False
            
            current = current_time or datetime.now(timezone.utc)
            gap = (current - presence.last_seen).total_seconds()
            
            if gap > max_gap_seconds:
                del self._zones[zone][object_type]
                
                # Clean up empty zones
                if not self._zones[zone]:
                    del self._zones[zone]
                
                logger.debug(f"Cleared stale presence: {object_type} at {zone}")
                return True
            
            return False
    
    def cleanup_old_data(self, current_time: Optional[datetime] = None):
        """
        Remove data older than retention period.
        
        Args:
            current_time: Current time
        """
        current = current_time or datetime.now(timezone.utc)
        cutoff = current - timedelta(hours=self.retention_hours)
        
        with self._lock:
            zones_to_remove = []
            
            for zone, objects in self._zones.items():
                objects_to_remove = []
                
                for obj_type, presence in objects.items():
                    if presence.last_seen < cutoff:
                        objects_to_remove.append(obj_type)
                
                for obj_type in objects_to_remove:
                    del objects[obj_type]
                
                if not objects:
                    zones_to_remove.append(zone)
            
            for zone in zones_to_remove:
                del self._zones[zone]
            
            if zones_to_remove or any(objects_to_remove for objects_to_remove in [[]] ):
                logger.debug("Cleaned up old short-term data")
    
    def get_context_snapshot(self) -> ShortTermContext:
        """
        Get a snapshot of the entire short-term context.
        
        Returns:
            ShortTermContext with all zone data
        """
        with self._lock:
            zones = {}
            for zone_name, objects in self._zones.items():
                zones[zone_name] = ZoneContext(
                    zone=zone_name,
                    objects=dict(objects),
                    last_updated=self._last_updated
                )
            
            return ShortTermContext(
                zones=zones,
                start_time=self._start_time,
                last_updated=self._last_updated
            )
    
    def get_active_objects_in_zone(self, zone: str) -> List[str]:
        """
        Get list of active object types in a zone.
        
        Args:
            zone: Zone name
            
        Returns:
            List of object type names
        """
        with self._lock:
            if zone not in self._zones:
                return []
            return list(self._zones[zone].keys())
    
    def get_recent_frame_ids(
        self,
        zone: str,
        object_type: str,
        limit: int = 10
    ) -> List[str]:
        """
        Get recent frame IDs for an object in a zone.
        
        Args:
            zone: Zone name
            object_type: Object type
            limit: Maximum frames to return
            
        Returns:
            List of frame IDs
        """
        presence = self.get_presence(zone, object_type)
        if presence:
            return presence.frame_ids[-limit:]
        return []
    
    def reset(self):
        """Clear all short-term memory."""
        with self._lock:
            self._zones.clear()
            self._start_time = datetime.now(timezone.utc)
            self._last_updated = datetime.now(timezone.utc)
            logger.info("Short-term memory reset")
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        with self._lock:
            return {
                "zones": {
                    zone: {
                        obj_type: {
                            "first_seen": presence.first_seen.isoformat(),
                            "last_seen": presence.last_seen.isoformat(),
                            "count": presence.count,
                            "frame_count": len(presence.frame_ids)
                        }
                        for obj_type, presence in objects.items()
                    }
                    for zone, objects in self._zones.items()
                },
                "start_time": self._start_time.isoformat(),
                "last_updated": self._last_updated.isoformat(),
                "retention_hours": self.retention_hours
            }


# Global short-term memory instance
short_term_memory = ShortTermMemory()
