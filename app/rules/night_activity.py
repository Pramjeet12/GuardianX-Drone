"""
Night activity detection rule.
Detects any significant activity during nighttime hours.
"""

from datetime import datetime, time, timezone
from typing import Optional, Dict, Any, List, Tuple
import logging

from app.config import settings, is_night_time
from app.schemas import Alert, AlertType, Severity, ProcessedFrame

logger = logging.getLogger(__name__)


class NightActivityRule:
    """
    Rule for detecting activity during nighttime hours.
    
    Triggers when:
    - Any person or vehicle is detected during night hours (default 00:00-05:00)
    """
    
    def __init__(
        self,
        night_start_hour: int = 0,
        night_end_hour: int = 5,
        cooldown_minutes: float = 10.0,
        min_detections: int = 1
    ):
        """
        Initialize night activity rule.
        
        Args:
            night_start_hour: Hour when night starts (0-23)
            night_end_hour: Hour when night ends (0-23)
            cooldown_minutes: Cooldown between alerts for same zone
            min_detections: Minimum detections to trigger alert
        """
        self.night_start_hour = night_start_hour
        self.night_end_hour = night_end_hour
        self.cooldown_minutes = cooldown_minutes
        self.min_detections = min_detections
        
        # Track alerts per zone
        self._last_alert_time: Dict[str, datetime] = {}
        
        # Track detections per zone for multi-detection requirement
        self._zone_detections: Dict[str, List[datetime]] = {}
        
        logger.info(
            f"Night activity rule initialized: hours={night_start_hour}:00-{night_end_hour}:00"
        )
    
    def is_night(self, timestamp: datetime) -> bool:
        """Check if timestamp is during night hours."""
        hour = timestamp.hour
        
        # Handle case where night spans midnight
        if self.night_start_hour <= self.night_end_hour:
            # Simple range: e.g., 0-5
            return self.night_start_hour <= hour < self.night_end_hour
        else:
            # Spans midnight: e.g., 22-6
            return hour >= self.night_start_hour or hour < self.night_end_hour
    
    def evaluate(
        self,
        frame: ProcessedFrame,
        current_time: Optional[datetime] = None
    ) -> Optional[Alert]:
        """
        Evaluate if night activity occurred.
        
        Args:
            frame: Processed frame with detections
            current_time: Current time
            
        Returns:
            Alert if night activity detected
        """
        current = current_time or datetime.now(timezone.utc)
        
        # Check if it's night time
        if not self.is_night(current):
            return None
        
        # Check if there are any relevant detections
        relevant_objects = self._get_relevant_objects(frame.objects)
        if not relevant_objects:
            return None
        
        # Track detection
        zone_key = frame.zone or "unknown"
        if zone_key not in self._zone_detections:
            self._zone_detections[zone_key] = []
        
        # Add current detection
        self._zone_detections[zone_key].append(current)
        
        # Clean old detections (keep last 10 minutes)
        cutoff = current.timestamp() - 600  # 10 minutes
        self._zone_detections[zone_key] = [
            dt for dt in self._zone_detections[zone_key]
            if dt.timestamp() > cutoff
        ]
        
        # Check if we have enough detections
        if len(self._zone_detections[zone_key]) < self.min_detections:
            return None
        
        # Check cooldown
        if not self._check_cooldown(zone_key, current):
            logger.debug(f"Night activity alert in cooldown for {zone_key}")
            return None
        
        # Update cooldown
        self._last_alert_time[zone_key] = current
        
        # Determine severity based on what was detected
        has_person = "person" in relevant_objects
        severity = Severity.MEDIUM if has_person else Severity.LOW
        
        # Generate alert
        import uuid
        alert = Alert(
            alert_id=f"alert_{uuid.uuid4().hex[:12]}",
            alert_type=AlertType.NIGHT_ACTIVITY,
            drone_id=frame.drone_id,
            timestamp=current,
            zone=frame.zone,
            description=self._format_description(
                frame.zone,
                relevant_objects,
                current
            ),
            severity=severity,
            related_frames=[frame.frame_id],
            metadata={
                "detected_objects": relevant_objects,
                "object_counts": frame.object_counts,
                "time_hour": current.hour,
                "time_minute": current.minute,
                "detection_count": len(self._zone_detections[zone_key])
            }
        )
        
        logger.warning(f"NIGHT ACTIVITY ALERT: {alert.description}")
        
        # Clear detections after alert
        self._zone_detections[zone_key] = []
        
        return alert
    
    def evaluate_from_context(
        self,
        zone: str,
        context: Dict[str, Any],
        drone_id: str,
        current_time: Optional[datetime] = None
    ) -> Optional[Alert]:
        """
        Evaluate using context data.
        
        Args:
            zone: Zone name
            context: Context dictionary
            drone_id: Drone identifier
            current_time: Current time
            
        Returns:
            Alert if night activity detected
        """
        current = current_time or datetime.now(timezone.utc)
        
        # Check if it's night time
        if not self.is_night(current):
            return None
        
        # Check for persons
        persons = context.get("persons", {})
        has_person = persons.get("present", False)
        
        # Check for vehicles
        vehicles = context.get("vehicles", {})
        has_vehicle = any(v.get("present", False) for v in vehicles.values())
        
        if not has_person and not has_vehicle:
            return None
        
        # Check cooldown
        if not self._check_cooldown(zone, current):
            return None
        
        # Update cooldown
        self._last_alert_time[zone] = current
        
        # Collect frame IDs
        frame_ids = []
        if has_person:
            frame_ids.extend(persons.get("frame_ids", []))
        for v_info in vehicles.values():
            if v_info.get("present"):
                frame_ids.extend(v_info.get("frame_ids", []))
        
        # Build object list
        objects = []
        if has_person:
            objects.append("person")
        for v_type, v_info in vehicles.items():
            if v_info.get("present"):
                objects.append(v_type)
        
        severity = Severity.MEDIUM if has_person else Severity.LOW
        
        import uuid
        alert = Alert(
            alert_id=f"alert_{uuid.uuid4().hex[:12]}",
            alert_type=AlertType.NIGHT_ACTIVITY,
            drone_id=drone_id,
            timestamp=current,
            zone=zone,
            description=self._format_description(zone, objects, current),
            severity=severity,
            related_frames=frame_ids[:10],
            metadata={
                "detected_objects": objects,
                "time_hour": current.hour,
                "time_minute": current.minute
            }
        )
        
        logger.warning(f"NIGHT ACTIVITY ALERT: {alert.description}")
        
        return alert
    
    def _check_cooldown(self, zone: str, current_time: datetime) -> bool:
        """Check if enough time has passed since last alert."""
        if zone not in self._last_alert_time:
            return True
        
        elapsed = (current_time - self._last_alert_time[zone]).total_seconds() / 60
        return elapsed >= self.cooldown_minutes
    
    def _get_relevant_objects(self, objects: List[str]) -> List[str]:
        """Filter for objects relevant to night activity."""
        relevant = ['person', 'car', 'truck', 'bus', 'motorcycle', 'bicycle']
        return [obj for obj in objects if obj in relevant]
    
    def _format_description(
        self,
        zone: Optional[str],
        objects: List[str],
        timestamp: datetime
    ) -> str:
        """Format alert description."""
        time_str = timestamp.strftime("%H:%M")
        objects_str = ", ".join(objects)
        zone_str = zone or "unspecified location"
        return f"Night activity detected at {time_str} in {zone_str}. Objects: {objects_str}."
    
    def set_night_hours(self, start_hour: int, end_hour: int):
        """Update night hours configuration."""
        self.night_start_hour = start_hour
        self.night_end_hour = end_hour
        logger.info(f"Night hours updated: {start_hour}:00-{end_hour}:00")
    
    def get_night_hours(self) -> Tuple[int, int]:
        """Get current night hour configuration."""
        return (self.night_start_hour, self.night_end_hour)
    
    def reset_cooldown(self, zone: Optional[str] = None):
        """Reset cooldown."""
        if zone:
            self._last_alert_time.pop(zone, None)
            self._zone_detections.pop(zone, None)
        else:
            self._last_alert_time.clear()
            self._zone_detections.clear()
    
    def get_status(self) -> Dict[str, Any]:
        """Get rule status."""
        return {
            "rule": "night_activity",
            "night_start_hour": self.night_start_hour,
            "night_end_hour": self.night_end_hour,
            "cooldown_minutes": self.cooldown_minutes,
            "min_detections": self.min_detections,
            "zones_in_cooldown": list(self._last_alert_time.keys()),
            "active_detections": {
                zone: len(dets) for zone, dets in self._zone_detections.items()
            }
        }
