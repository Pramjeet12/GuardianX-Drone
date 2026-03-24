"""
Restricted zone entry detection rule.
Detects when any person or vehicle enters a restricted zone.
"""

from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
import logging

from app.config import RESTRICTED_ZONES, is_restricted_zone
from app.schemas import Alert, AlertType, Severity, ProcessedFrame

logger = logging.getLogger(__name__)


class RestrictedZoneRule:
    """
    Rule for detecting unauthorized entry to restricted zones.
    
    Triggers when:
    - Any person or vehicle is detected in a restricted zone
    """
    
    def __init__(
        self,
        restricted_zones: Optional[List[str]] = None,
        cooldown_minutes: float = 5.0
    ):
        """
        Initialize restricted zone rule.
        
        Args:
            restricted_zones: List of restricted zone names
            cooldown_minutes: Cooldown between alerts for same zone
        """
        self.restricted_zones = set(restricted_zones or RESTRICTED_ZONES)
        self.cooldown_minutes = cooldown_minutes
        
        # Track alerts per zone
        self._last_alert_time: Dict[str, datetime] = {}
        
        logger.info(f"Restricted zone rule initialized: zones={self.restricted_zones}")
    
    def evaluate(
        self,
        frame: ProcessedFrame,
        current_time: Optional[datetime] = None
    ) -> Optional[Alert]:
        """
        Evaluate if a restricted zone entry occurred.
        
        Args:
            frame: Processed frame with detections
            current_time: Current time
            
        Returns:
            Alert if restricted zone entry detected
        """
        current = current_time or datetime.now(timezone.utc)
        
        # Check if zone is restricted
        if not is_restricted_zone(frame.zone):
            return None
        
        # Check if there are any detections
        if not frame.objects:
            return None
        
        # Check cooldown
        if not self._check_cooldown(frame.zone, current):
            logger.debug(f"Restricted zone alert in cooldown for {frame.zone}")
            return None
        
        # Update cooldown
        self._last_alert_time[frame.zone] = current
        
        # Determine severity based on what was detected
        has_person = "person" in frame.objects
        has_vehicle = any(
            obj in frame.objects
            for obj in ['car', 'truck', 'bus', 'motorcycle']
        )
        
        if has_person:
            severity = Severity.HIGH
            object_desc = "Person"
        elif has_vehicle:
            severity = Severity.HIGH
            object_desc = "Vehicle"
        else:
            severity = Severity.MEDIUM
            object_desc = "Object"
        
        # Generate alert
        import uuid
        alert = Alert(
            alert_id=f"alert_{uuid.uuid4().hex[:12]}",
            alert_type=AlertType.RESTRICTED_ZONE,
            drone_id=frame.drone_id,
            timestamp=current,
            zone=frame.zone,
            description=self._format_description(frame.zone, frame.objects),
            severity=severity,
            related_frames=[frame.frame_id],
            metadata={
                "detected_objects": frame.objects,
                "object_counts": frame.object_counts,
                "zone_type": "restricted"
            }
        )
        
        logger.warning(f"RESTRICTED ZONE ALERT: {alert.description}")
        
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
            Alert if restricted zone entry detected
        """
        current = current_time or datetime.now(timezone.utc)
        
        # Check if zone is restricted
        if not is_restricted_zone(zone):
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
        
        import uuid
        alert = Alert(
            alert_id=f"alert_{uuid.uuid4().hex[:12]}",
            alert_type=AlertType.RESTRICTED_ZONE,
            drone_id=drone_id,
            timestamp=current,
            zone=zone,
            description=self._format_description(zone, objects),
            severity=Severity.HIGH,
            related_frames=frame_ids[:10],
            metadata={
                "detected_objects": objects,
                "zone_type": "restricted"
            }
        )
        
        logger.warning(f"RESTRICTED ZONE ALERT: {alert.description}")
        
        return alert
    
    def _check_cooldown(self, zone: str, current_time: datetime) -> bool:
        """Check if enough time has passed since last alert."""
        if zone not in self._last_alert_time:
            return True
        
        elapsed = (current_time - self._last_alert_time[zone]).total_seconds() / 60
        return elapsed >= self.cooldown_minutes
    
    def _format_description(self, zone: str, objects: List[str]) -> str:
        """Format alert description."""
        objects_str = ", ".join(objects)
        return f"Unauthorized entry detected at {zone}. Objects: {objects_str}."
    
    def add_restricted_zone(self, zone: str):
        """Add a zone to restricted list."""
        self.restricted_zones.add(zone)
        logger.info(f"Added restricted zone: {zone}")
    
    def remove_restricted_zone(self, zone: str):
        """Remove a zone from restricted list."""
        self.restricted_zones.discard(zone)
        logger.info(f"Removed restricted zone: {zone}")
    
    def is_zone_restricted(self, zone: str) -> bool:
        """Check if a zone is restricted."""
        return zone in self.restricted_zones
    
    def reset_cooldown(self, zone: Optional[str] = None):
        """Reset cooldown."""
        if zone:
            self._last_alert_time.pop(zone, None)
        else:
            self._last_alert_time.clear()
    
    def get_status(self) -> Dict[str, Any]:
        """Get rule status."""
        return {
            "rule": "restricted_zone",
            "restricted_zones": list(self.restricted_zones),
            "cooldown_minutes": self.cooldown_minutes,
            "zones_in_cooldown": list(self._last_alert_time.keys())
        }
