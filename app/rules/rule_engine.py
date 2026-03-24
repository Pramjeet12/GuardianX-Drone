"""
Rule engine orchestrator.
Coordinates all security rules and collects alerts.
"""

from datetime import datetime, timezone
from typing import Optional, Dict, Any, List, Callable
import logging
import json
from pathlib import Path

from app.config import settings
from app.schemas import Alert, AlertType, Severity, ProcessedFrame
from app.context.context_builder import ContextBuilder
from app.rules.loitering import LoiteringRule
from app.rules.repeated_vehicle import RepeatedVehicleRule
from app.rules.restricted_zone import RestrictedZoneRule
from app.rules.night_activity import NightActivityRule

logger = logging.getLogger(__name__)


class RuleEngine:
    """
    Orchestrates all security rules and collects alerts.
    
    Manages:
    - Loitering detection
    - Repeated vehicle detection
    - Restricted zone entry
    - Night activity detection
    """
    
    def __init__(
        self,
        context_builder: ContextBuilder,
        clip_client: Optional[Any] = None,
        chroma_manager: Optional[Any] = None,
        alerts_file: Optional[str] = None,
        enable_loitering: bool = True,
        enable_repeated_vehicle: bool = True,
        enable_restricted_zone: bool = True,
        enable_night_activity: bool = True
    ):
        """
        Initialize rule engine with all rules.
        
        Args:
            context_builder: Context builder for rule evaluation
            clip_client: CLIP client for vehicle similarity
            alerts_file: Path to alerts output file
            enable_loitering: Enable loitering rule
            enable_repeated_vehicle: Enable repeated vehicle rule
            enable_restricted_zone: Enable restricted zone rule
            enable_night_activity: Enable night activity rule
        """
        self.context_builder = context_builder
        self.clip_client = clip_client
        self.chroma_manager = chroma_manager
        self.alerts_file = alerts_file or "./data/alerts.json"
        
        # Initialize rules
        self.rules: Dict[str, Any] = {}
        
        if enable_loitering:
            self.rules['loitering'] = LoiteringRule(
                threshold_minutes=settings.loitering_threshold_minutes
            )
        
        if enable_repeated_vehicle:
            self.rules['repeated_vehicle'] = RepeatedVehicleRule(
                similarity_threshold=settings.clip_similarity_threshold
            )
        
        if enable_restricted_zone:
            self.rules['restricted_zone'] = RestrictedZoneRule()
        
        if enable_night_activity:
            self.rules['night_activity'] = NightActivityRule(
                night_start_hour=settings.night_start_hour,
                night_end_hour=settings.night_end_hour
            )
        
        # Alert storage
        from collections import deque
        self._alerts: deque = deque(maxlen=1000)
        self._alert_callbacks: List[Callable[[Alert], None]] = []
        
        # Ensure alerts file exists
        self._ensure_alerts_file()
        
        logger.info(f"Rule engine initialized with {len(self.rules)} rules: {list(self.rules.keys())}")
    
    def _ensure_alerts_file(self):
        """Ensure alerts file exists."""
        alerts_path = Path(self.alerts_file)
        if not alerts_path.exists():
            alerts_path.parent.mkdir(parents=True, exist_ok=True)
            with open(alerts_path, 'w') as f:
                json.dump([], f)
    
    def evaluate_frame(
        self,
        frame: ProcessedFrame,
        current_time: Optional[datetime] = None
    ) -> List[Alert]:
        """
        Evaluate all rules for a processed frame.
        
        Args:
            frame: Processed frame with detections
            current_time: Current time (for simulation)
            
        Returns:
            List of alerts generated
        """
        current = current_time or datetime.now(timezone.utc)
        alerts: List[Alert] = []
        
        # Skip if no detections
        if not frame.objects:
            return alerts
        
        # Update context with frame
        self.context_builder.update_context_from_frame(frame)
        
        # Get context for rule evaluation
        context = self.context_builder.get_context_for_rules(
            zone=frame.zone,
            current_time=current
        )
        
        # Evaluate loitering rule
        if 'loitering' in self.rules:
            try:
                alert = self.rules['loitering'].evaluate(
                    zone=frame.zone,
                    context=context,
                    drone_id=frame.drone_id,
                    current_time=current
                )
                if alert:
                    alerts.append(alert)
            except Exception as e:
                logger.error(f"Loitering rule evaluation failed: {e}")
        
        # Evaluate restricted zone rule
        if 'restricted_zone' in self.rules:
            try:
                alert = self.rules['restricted_zone'].evaluate(
                    frame=frame,
                    current_time=current
                )
                if alert:
                    alerts.append(alert)
            except Exception as e:
                logger.error(f"Restricted zone rule evaluation failed: {e}")
        
        # Evaluate night activity rule
        if 'night_activity' in self.rules:
            try:
                alert = self.rules['night_activity'].evaluate(
                    frame=frame,
                    current_time=current
                )
                if alert:
                    alerts.append(alert)
            except Exception as e:
                logger.error(f"Night activity rule evaluation failed: {e}")
        
        # Process alerts
        for alert in alerts:
            self._process_alert(alert)
        
        return alerts
    
    def evaluate_vehicle_embedding(
        self,
        frame: ProcessedFrame,
        vehicle_type: str,
        vehicle_embedding: List[float],
        current_time: Optional[datetime] = None
    ) -> Optional[Alert]:
        """
        Evaluate repeated vehicle rule with a precomputed CLIP embedding.
        
        Args:
            frame: Processed frame
            vehicle_type: Type of vehicle (car, truck, bus, motorcycle)
            vehicle_embedding: CLIP embedding of the vehicle
            current_time: Current time
            
        Returns:
            Alert if similar vehicle found, None otherwise
        """
        current = current_time or datetime.now(timezone.utc)
        
        if 'repeated_vehicle' not in self.rules:
            return None
        
        if not self.chroma_manager:
            logger.warning("Cannot evaluate repeated vehicle: ChromaDB manager not set")
            return None
        
        try:
            alert = self.rules['repeated_vehicle'].evaluate(
                object_type=vehicle_type,
                current_embedding=vehicle_embedding,
                current_frame_id=frame.frame_id,
                current_timestamp=current,
                zone=frame.zone,
                drone_id=frame.drone_id,
                chroma=self.chroma_manager
            )
            
            if alert:
                self._process_alert(alert)
                return alert
                
        except Exception as e:
            logger.error(f"Repeated vehicle rule evaluation failed: {e}")
        
        return None
    
    def evaluate_with_vehicle_image(
        self,
        frame: ProcessedFrame,
        vehicle_image: Any,
        vehicle_type: str,
        current_time: Optional[datetime] = None
    ) -> List[Alert]:
        """
        Evaluate rules with a cropped vehicle image.
        
        Args:
            frame: Processed frame
            vehicle_image: Cropped vehicle image (numpy array)
            vehicle_type: Type of vehicle
            current_time: Current time
            
        Returns:
            List of alerts generated
        """
        current = current_time or datetime.now(timezone.utc)
        alerts: List[Alert] = []
        
        # First run standard evaluation
        standard_alerts = self.evaluate_frame(frame, current)
        alerts.extend(standard_alerts)
        
        # Then check repeated vehicle with image
        if 'repeated_vehicle' in self.rules and self.clip_client:
            try:
                # Get embedding from vehicle image
                embedding = self.clip_client.get_image_embedding(vehicle_image)
                if embedding:
                    alert = self.rules['repeated_vehicle'].evaluate(
                        object_type=vehicle_type,
                        current_embedding=embedding,
                        current_frame_id=frame.frame_id,
                        current_timestamp=current,
                        zone=frame.zone,
                        drone_id=frame.drone_id,
                        chroma=self.chroma_manager
                    )
                    if alert:
                        # Avoid duplicate alerts
                        if not any(a.alert_type == AlertType.REPEATED_VEHICLE for a in alerts):
                            alerts.append(alert)
                            self._process_alert(alert)
            except Exception as e:
                logger.error(f"Vehicle evaluation failed: {e}")
        
        return alerts
    
    def _process_alert(self, alert: Alert):
        """Process a generated alert."""
        # Store in memory
        self._alerts.append(alert)
        
        # Save to file
        self._save_alert(alert)
        
        # Notify callbacks
        for callback in self._alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                logger.error(f"Alert callback failed: {e}")
        
        logger.info(
            f"Alert generated: {alert.alert_type.value} - {alert.description}"
        )
    
    def _save_alert(self, alert: Alert):
        """Save alert to JSON file."""
        try:
            # Read existing alerts
            with open(self.alerts_file, 'r') as f:
                alerts_data = json.load(f)
            
            # Add new alert
            alerts_data.append(alert.model_dump(mode='json'))
            
            # Write back
            with open(self.alerts_file, 'w') as f:
                json.dump(alerts_data, f, indent=2, default=str)
            
        except Exception as e:
            logger.error(f"Failed to save alert to file: {e}")
    
    def get_alerts(
        self,
        alert_type: Optional[AlertType] = None,
        severity: Optional[Severity] = None,
        zone: Optional[str] = None,
        since: Optional[datetime] = None,
        limit: int = 100
    ) -> List[Alert]:
        """
        Get alerts with optional filtering.
        
        Args:
            alert_type: Filter by alert type
            severity: Filter by severity
            zone: Filter by zone
            since: Filter by timestamp
            limit: Maximum alerts to return
            
        Returns:
            List of matching alerts
        """
        alerts = self._alerts.copy()
        
        if alert_type:
            alerts = [a for a in alerts if a.alert_type == alert_type]
        
        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        
        if zone:
            alerts = [a for a in alerts if a.zone == zone]
        
        if since:
            alerts = [a for a in alerts if a.timestamp >= since]
        
        # Sort by timestamp descending
        alerts = list(alerts)
        alerts.sort(key=lambda a: a.timestamp, reverse=True)
        
        return alerts[:limit]
    
    def get_recent_alerts(
        self,
        minutes: int = 30,
        limit: int = 10
    ) -> List[Alert]:
        """Get recent alerts."""
        cutoff = datetime.now(timezone.utc)
        from datetime import timedelta
        cutoff = cutoff - timedelta(minutes=minutes)
        
        return self.get_alerts(since=cutoff, limit=limit)
    
    def load_alerts_from_file(self) -> List[Alert]:
        """Load alerts from file into memory."""
        try:
            with open(self.alerts_file, 'r') as f:
                alerts_data = json.load(f)
            
            self._alerts = [Alert(**a) for a in alerts_data]
            logger.info(f"Loaded {len(self._alerts)} alerts from file")
            
            return self._alerts
        except Exception as e:
            logger.error(f"Failed to load alerts from file: {e}")
            return []
    
    def clear_alerts(self, save_to_file: bool = True):
        """Clear all alerts."""
        self._alerts = []
        
        if save_to_file:
            with open(self.alerts_file, 'w') as f:
                json.dump([], f)
        
        logger.info("Alerts cleared")
    
    def add_alert_callback(self, callback: Callable[[Alert], None]):
        """Add callback for new alerts."""
        self._alert_callbacks.append(callback)
    
    def remove_alert_callback(self, callback: Callable[[Alert], None]):
        """Remove alert callback."""
        if callback in self._alert_callbacks:
            self._alert_callbacks.remove(callback)
    
    def enable_rule(self, rule_name: str, **kwargs):
        """Enable a disabled rule."""
        if rule_name == 'loitering' and rule_name not in self.rules:
            self.rules['loitering'] = LoiteringRule(**kwargs)
        elif rule_name == 'repeated_vehicle' and rule_name not in self.rules:
            self.rules['repeated_vehicle'] = RepeatedVehicleRule(
                clip_client=self.clip_client, **kwargs
            )
        elif rule_name == 'restricted_zone' and rule_name not in self.rules:
            self.rules['restricted_zone'] = RestrictedZoneRule(**kwargs)
        elif rule_name == 'night_activity' and rule_name not in self.rules:
            self.rules['night_activity'] = NightActivityRule(**kwargs)
        
        logger.info(f"Rule enabled: {rule_name}")
    
    def disable_rule(self, rule_name: str):
        """Disable a rule."""
        if rule_name in self.rules:
            del self.rules[rule_name]
            logger.info(f"Rule disabled: {rule_name}")
    
    def reset_all_rules(self):
        """Reset all rule cooldowns and state."""
        for rule in self.rules.values():
            if hasattr(rule, 'reset_cooldown'):
                rule.reset_cooldown()
        logger.info("All rules reset")
    
    def get_rule_status(self, rule_name: Optional[str] = None) -> Dict[str, Any]:
        """Get status of rules."""
        if rule_name:
            if rule_name in self.rules:
                return self.rules[rule_name].get_status()
            return {"error": f"Rule not found: {rule_name}"}
        
        return {
            name: rule.get_status()
            for name, rule in self.rules.items()
        }
    
    def get_status(self) -> Dict[str, Any]:
        """Get overall engine status."""
        return {
            "enabled_rules": list(self.rules.keys()),
            "total_alerts": len(self._alerts),
            "alerts_by_type": self._count_alerts_by_type(),
            "alerts_by_severity": self._count_alerts_by_severity(),
            "rule_status": self.get_rule_status()
        }
    
    def _count_alerts_by_type(self) -> Dict[str, int]:
        """Count alerts by type."""
        counts = {}
        for alert in self._alerts:
            type_name = alert.alert_type.value
            counts[type_name] = counts.get(type_name, 0) + 1
        return counts
    
    def _count_alerts_by_severity(self) -> Dict[str, int]:
        """Count alerts by severity."""
        counts = {}
        for alert in self._alerts:
            sev_name = alert.severity.value
            counts[sev_name] = counts.get(sev_name, 0) + 1
        return counts


class SimulatedRuleEngine(RuleEngine):
    """Rule engine for simulation with predefined scenarios."""
    
    def __init__(
        self,
        context_builder: ContextBuilder,
        alerts_file: Optional[str] = None
    ):
        """Initialize simulated rule engine."""
        super().__init__(
            context_builder=context_builder,
            clip_client=None,  # Use simulated CLIP
            alerts_file=alerts_file
        )
        
        # Use simulated CLIP client
        from app.vlm_client.clip_client import SimulatedCLIPClient
        self.clip_client = SimulatedCLIPClient()
        
        # Update repeated vehicle rule with simulated client
        if 'repeated_vehicle' in self.rules:
            self.rules['repeated_vehicle'].clip_client = self.clip_client
    
    def inject_alert(
        self,
        alert_type: AlertType,
        drone_id: str = "drone_01",
        zone: str = "Zone A",
        description: str = "Simulated alert",
        severity: Severity = Severity.MEDIUM
    ) -> Alert:
        """Inject a simulated alert for testing."""
        import uuid
        
        alert = Alert(
            alert_id=f"alert_{uuid.uuid4().hex[:12]}",
            alert_type=alert_type,
            drone_id=drone_id,
            timestamp=datetime.now(timezone.utc),
            zone=zone,
            description=description,
            severity=severity,
            related_frames=[],
            metadata={"simulated": True}
        )
        
        self._process_alert(alert)
        
        return alert


# Factory function
def create_rule_engine(
    context_builder: ContextBuilder,
    clip_client: Optional[Any] = None,
    chroma_manager: Optional[Any] = None,
    simulated: bool = False,
    **kwargs
) -> RuleEngine:
    """
    Factory function to create rule engine.
    
    Args:
        context_builder: Context builder instance
        clip_client: CLIP client (optional)
        chroma_manager: ChromaDB manager for vehicle similarity
        simulated: Whether to use simulated engine
        **kwargs: Additional arguments
        
    Returns:
        RuleEngine instance
    """
    if simulated:
        return SimulatedRuleEngine(
            context_builder=context_builder,
            **kwargs
        )
    
    return RuleEngine(
        context_builder=context_builder,
        clip_client=clip_client,
        chroma_manager=chroma_manager,
        **kwargs
    )
