"""
Loitering detection rule.
Detects when a person is continuously present in a zone for an extended period.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any, List
import logging

from app.config import settings
from app.context.short_term import ShortTermMemory
from app.schemas import Alert, AlertType, Severity

logger = logging.getLogger(__name__)


class LoiteringRule:
    """
    Rule for detecting loitering behavior.
    
    Triggers when:
    - A person is detected in a zone
    - The person has been continuously present for >= threshold minutes
    - "Continuously present" means detections within gap threshold
    """
    
    def __init__(
        self,
        threshold_minutes: float = None,
        gap_threshold_seconds: float = 120.0,
        cooldown_minutes: float = 10.0
    ):
        """
        Initialize loitering rule.
        
        Args:
            threshold_minutes: Minimum loitering duration (uses config default)
            gap_threshold_seconds: Max gap between detections to consider continuous
            cooldown_minutes: Time before triggering again for same zone
        """
        self.threshold_minutes = threshold_minutes or settings.loitering_threshold_minutes
        self.gap_threshold_seconds = gap_threshold_seconds
        self.cooldown_minutes = cooldown_minutes
        
        # Track when alerts were last triggered per zone
        self._last_alert_time: Dict[str, datetime] = {}
        
        logger.info(
            f"Loitering rule initialized: threshold={self.threshold_minutes}min, "
            f"gap={self.gap_threshold_seconds}s, cooldown={self.cooldown_minutes}min"
        )
    
    def evaluate(
        self,
        zone: str,
        context: Dict[str, Any],
        drone_id: str,
        current_time: Optional[datetime] = None
    ) -> Optional[Alert]:
        """
        Evaluate if loitering is occurring in a zone.
        
        Args:
            zone: Zone name
            context: Context from ContextBuilder.get_context_for_rules()
            drone_id: Drone identifier
            current_time: Current time
            
        Returns:
            Alert if loitering detected, None otherwise
        """
        current = current_time or datetime.now(timezone.utc)
        
        # Get person presence info
        persons = context.get("persons", {})
        
        if not persons.get("present", False):
            return None
        
        duration_minutes = persons.get("duration_minutes", 0)
        is_continuous = persons.get("is_continuous", False)
        
        # Check if loitering criteria met
        if duration_minutes < self.threshold_minutes:
            return None
        
        if not is_continuous:
            return None
        
        # Check cooldown
        if not self._check_cooldown(zone, current):
            logger.debug(f"Loitering alert in cooldown for zone {zone}")
            return None
        
        # Update last alert time
        self._last_alert_time[zone] = current
        
        # Get related frames
        frame_ids = persons.get("frame_ids", [])
        first_seen = persons.get("first_seen", current)
        
        # Generate alert
        import uuid
        alert = Alert(
            alert_id=f"alert_{uuid.uuid4().hex[:12]}",
            alert_type=AlertType.LOITERING,
            drone_id=drone_id,
            timestamp=current,
            zone=zone,
            description=self._format_description(zone, first_seen, duration_minutes),
            severity=Severity.MEDIUM,
            related_frames=frame_ids[-10:],
            metadata={
                "duration_minutes": duration_minutes,
                "first_seen": first_seen.isoformat() if isinstance(first_seen, datetime) else first_seen,
                "threshold_minutes": self.threshold_minutes
            }
        )
        
        logger.info(f"LOITERING ALERT: {alert.description}")
        
        return alert
    
    def _check_cooldown(self, zone: str, current_time: datetime) -> bool:
        """Check if enough time has passed since last alert for zone."""
        if zone not in self._last_alert_time:
            return True
        
        elapsed = (current_time - self._last_alert_time[zone]).total_seconds() / 60
        return elapsed >= self.cooldown_minutes
    
    def _format_description(
        self,
        zone: str,
        first_seen: datetime,
        duration_minutes: float
    ) -> str:
        """Format alert description."""
        if isinstance(first_seen, datetime):
            first_seen_str = first_seen.strftime("%H:%M:%S")
        else:
            first_seen_str = str(first_seen)
        
        return (
            f"Person loitering at {zone} since {first_seen_str}. "
            f"Duration: {duration_minutes:.1f} minutes."
        )
    
    def reset_cooldown(self, zone: Optional[str] = None):
        """
        Reset cooldown for a zone or all zones.
        
        Args:
            zone: Zone to reset, or None for all zones
        """
        if zone:
            self._last_alert_time.pop(zone, None)
        else:
            self._last_alert_time.clear()
    
    def get_status(self) -> Dict[str, Any]:
        """Get rule status."""
        return {
            "rule": "loitering",
            "threshold_minutes": self.threshold_minutes,
            "gap_threshold_seconds": self.gap_threshold_seconds,
            "cooldown_minutes": self.cooldown_minutes,
            "zones_in_cooldown": list(self._last_alert_time.keys())
        }


def check_loitering(
    short_term: ShortTermMemory,
    zone: str,
    drone_id: str,
    threshold_minutes: float = 3.0,
    current_time: Optional[datetime] = None
) -> Optional[Alert]:
    """
    Convenience function to check for loitering.
    
    Args:
        short_term: Short-term memory instance
        zone: Zone to check
        drone_id: Drone identifier
        threshold_minutes: Loitering threshold
        current_time: Current time
        
    Returns:
        Alert if loitering detected
    """
    current = current_time or datetime.now(timezone.utc)
    
    # Get person presence
    presence = short_term.get_presence(zone, "person")
    if not presence:
        return None
    
    # Calculate duration
    duration = short_term.get_presence_minutes(zone, "person")
    is_continuous = short_term.is_continuously_present(
        zone, "person", current_time=current
    )
    
    if duration >= threshold_minutes and is_continuous:
        import uuid
        return Alert(
            alert_id=f"alert_{uuid.uuid4().hex[:12]}",
            alert_type=AlertType.LOITERING,
            drone_id=drone_id,
            timestamp=current,
            zone=zone,
            description=f"Person loitering at {zone} since {presence.first_seen.strftime('%H:%M:%S')}",
            severity=Severity.MEDIUM,
            related_frames=presence.frame_ids[-10:]
        )
    
    return None
