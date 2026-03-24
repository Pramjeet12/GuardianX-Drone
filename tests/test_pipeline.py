"""
Test cases for the Drone Security Analyst Agent.
"""

import pytest
import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch, MagicMock
import numpy as np

# Test imports
from app.schemas import (
    Alert, AlertType, Severity, ProcessedFrame, TelemetryRecord,
    Detection, BoundingBox, YOLODetectionResult, QueryType
)
from app.config import ZONE_MAP, RESTRICTED_ZONES, is_restricted_zone, is_night_time, get_zone_from_coordinates


class TestConfig:
    """Test configuration utilities."""
    
    def test_zone_map_structure(self):
        """Test zone map has required structure."""
        # Check that zone map has entries
        assert len(ZONE_MAP) > 0
        
        # Check known zones exist
        zones = list(ZONE_MAP.values())
        assert "main_gate" in zones
        assert "parking_lot" in zones
        assert "restricted_zone_a" in zones
    
    def test_is_restricted_zone(self):
        """Test restricted zone detection."""
        # restricted_zone_a is restricted by default
        assert is_restricted_zone("restricted_zone_a") == True
        assert is_restricted_zone("parking_lot") == False
        assert is_restricted_zone("Unknown Zone") == False
    
    def test_is_night_time(self):
        """Test night time detection."""
        # 2 AM should be night
        night_time = datetime(2024, 1, 1, 2, 0, 0)
        assert is_night_time(night_time) == True
        
        # 10 AM should not be night
        day_time = datetime(2024, 1, 1, 10, 0, 0)
        assert is_night_time(day_time) == False
        
        # Edge case: 5 AM (boundary)
        boundary_time = datetime(2024, 1, 1, 5, 0, 0)
        assert is_night_time(boundary_time) == False
    
    def test_get_zone_from_coordinates(self):
        """Test zone lookup from GPS coordinates."""
        # Coordinates for main_gate
        zone = get_zone_from_coordinates(12.9716, 77.5946)
        assert zone == "main_gate"
        
        # Coordinates outside all zones
        zone = get_zone_from_coordinates(0.0, 0.0)
        assert zone == "unknown"


class TestSchemas:
    """Test Pydantic schemas."""
    
    def test_detection_schema(self):
        """Test Detection schema."""
        det = Detection(
            class_name="person",
            confidence=0.95,
            bbox=BoundingBox(x1=100, y1=100, x2=200, y2=300)
        )
        assert det.class_name == "person"
        assert det.confidence == 0.95
        assert det.bbox.x1 == 100
    
    def test_processed_frame_schema(self):
        """Test ProcessedFrame schema."""
        frame = ProcessedFrame(
            frame_id="drone_01_frame_000001",
            drone_id="drone_01",
            frame_number=1,
            timestamp=datetime.now(timezone.utc),
            zone="parking_lot",
            latitude=12.9718,
            longitude=77.5948,
            altitude=100.0,
            objects=["person", "car"],
            object_counts={"person": 1, "car": 2}
        )
        assert frame.frame_id == "drone_01_frame_000001"
        assert "person" in frame.objects
        assert frame.object_counts["car"] == 2
    
    def test_alert_schema(self):
        """Test Alert schema."""
        alert = Alert(
            alert_id="alert_123456789012",
            alert_type=AlertType.LOITERING,
            drone_id="drone_01",
            timestamp=datetime.now(timezone.utc),
            zone="parking_lot",
            description="Person loitering in parking_lot for 5 minutes",
            severity=Severity.MEDIUM,
            related_frames=["frame_1", "frame_2"]
        )
        assert alert.alert_type == AlertType.LOITERING
        assert alert.severity == Severity.MEDIUM
        assert len(alert.related_frames) == 2
    
    def test_telemetry_record_schema(self):
        """Test TelemetryRecord schema."""
        telemetry = TelemetryRecord(
            drone_id="drone_01",
            timestamp=datetime.now(timezone.utc),
            latitude=12.9718,
            longitude=77.5948,
            altitude=100.0
        )
        assert telemetry.latitude == 12.9718
        assert telemetry.drone_id == "drone_01"


class TestLoiteringRule:
    """Test loitering detection rule."""
    
    def test_loitering_detection(self):
        """Test loitering is detected after threshold."""
        from app.rules.loitering import LoiteringRule
        
        rule = LoiteringRule(threshold_minutes=3.0)
        
        # Create mock context with person present for 4 minutes
        context = {
            "persons": {
                "present": True,
                "duration_minutes": 4.0,
                "is_continuous": True,
                "first_seen": datetime.now(timezone.utc) - timedelta(minutes=4),
                "frame_ids": ["frame_1", "frame_2"]
            }
        }
        
        alert = rule.evaluate(
            zone="parking_lot",
            context=context,
            drone_id="drone_01"
        )
        
        assert alert is not None
        assert alert.alert_type == AlertType.LOITERING
    
    def test_no_loitering_below_threshold(self):
        """Test no alert when below threshold."""
        from app.rules.loitering import LoiteringRule
        
        rule = LoiteringRule(threshold_minutes=3.0)
        
        # Person present for only 2 minutes
        context = {
            "persons": {
                "present": True,
                "duration_minutes": 2.0,
                "is_continuous": True,
                "first_seen": datetime.now(timezone.utc) - timedelta(minutes=2),
                "frame_ids": ["frame_1"]
            }
        }
        
        alert = rule.evaluate(
            zone="parking_lot",
            context=context,
            drone_id="drone_01"
        )
        
        assert alert is None
    
    def test_loitering_cooldown(self):
        """Test cooldown prevents duplicate alerts."""
        from app.rules.loitering import LoiteringRule
        
        rule = LoiteringRule(threshold_minutes=3.0, cooldown_minutes=5.0)
        
        context = {
            "persons": {
                "present": True,
                "duration_minutes": 4.0,
                "is_continuous": True,
                "first_seen": datetime.now(timezone.utc) - timedelta(minutes=4),
                "frame_ids": ["frame_1"]
            }
        }
        
        # First alert should trigger
        alert1 = rule.evaluate(zone="parking_lot", context=context, drone_id="drone_01")
        assert alert1 is not None
        
        # Second immediate alert should not trigger (cooldown)
        alert2 = rule.evaluate(zone="parking_lot", context=context, drone_id="drone_01")
        assert alert2 is None


class TestRestrictedZoneRule:
    """Test restricted zone rule."""
    
    def test_restricted_zone_alert(self):
        """Test alert when person in restricted zone."""
        from app.rules.restricted_zone import RestrictedZoneRule
        
        rule = RestrictedZoneRule(restricted_zones=["restricted_zone_a"])
        
        frame = ProcessedFrame(
            frame_id="frame_001",
            drone_id="drone_01",
            frame_number=1,
            timestamp=datetime.now(timezone.utc),
            zone="restricted_zone_a",  # Restricted
            latitude=12.9722,
            longitude=77.5952,
            altitude=100.0,
            objects=["person"],
            object_counts={"person": 1}
        )
        
        alert = rule.evaluate(frame)
        
        assert alert is not None
        assert alert.alert_type == AlertType.RESTRICTED_ZONE
        assert alert.severity == Severity.HIGH
    
    def test_no_alert_in_normal_zone(self):
        """Test no alert in non-restricted zone."""
        from app.rules.restricted_zone import RestrictedZoneRule
        
        rule = RestrictedZoneRule(restricted_zones=["restricted_zone_a"])
        
        frame = ProcessedFrame(
            frame_id="frame_001",
            drone_id="drone_01",
            frame_number=1,
            timestamp=datetime.now(timezone.utc),
            zone="parking_lot",  # Not restricted
            latitude=12.9718,
            longitude=77.5948,
            altitude=100.0,
            objects=["person"],
            object_counts={"person": 1}
        )
        
        alert = rule.evaluate(frame)
        
        assert alert is None


class TestNightActivityRule:
    """Test night activity rule."""
    
    def test_night_activity_detection(self):
        """Test alert during night hours."""
        from app.rules.night_activity import NightActivityRule
        
        rule = NightActivityRule(night_start_hour=0, night_end_hour=5)
        
        # Create frame at 2 AM
        night_time = datetime(2024, 1, 1, 2, 0, 0, tzinfo=timezone.utc)
        
        frame = ProcessedFrame(
            frame_id="frame_001",
            drone_id="drone_01",
            frame_number=1,
            timestamp=night_time,
            zone="parking_lot",
            latitude=12.9718,
            longitude=77.5948,
            altitude=100.0,
            objects=["person"],
            object_counts={"person": 1}
        )
        
        alert = rule.evaluate(frame, current_time=night_time)
        
        assert alert is not None
        assert alert.alert_type == AlertType.NIGHT_ACTIVITY
    
    def test_no_alert_during_day(self):
        """Test no alert during day hours."""
        from app.rules.night_activity import NightActivityRule
        
        rule = NightActivityRule(night_start_hour=0, night_end_hour=5)
        
        # Create frame at 10 AM
        day_time = datetime(2024, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
        
        frame = ProcessedFrame(
            frame_id="frame_001",
            drone_id="drone_01",
            frame_number=1,
            timestamp=day_time,
            zone="parking_lot",
            latitude=12.9718,
            longitude=77.5948,
            altitude=100.0,
            objects=["person"],
            object_counts={"person": 1}
        )
        
        alert = rule.evaluate(frame, current_time=day_time)
        
        assert alert is None


class TestRepeatedVehicleRule:
    """Test repeated vehicle rule."""
    
    def test_repeated_vehicle_rule_init(self):
        """Test repeated vehicle rule initialization."""
        from app.rules.repeated_vehicle import RepeatedVehicleRule
        
        rule = RepeatedVehicleRule(
            similarity_threshold=0.8,
            time_window_hours=24
        )
        
        assert rule.similarity_threshold == 0.8
        assert rule.time_window_hours == 24


class TestContextBuilder:
    """Test context builder."""
    
    def test_context_builder_init(self):
        """Test context builder initialization."""
        from app.context.context_builder import ContextBuilder
        from app.context.short_term import ShortTermMemory
        from app.context.long_term import LongTermMemory
        
        # Create with mocked dependencies
        short_term = ShortTermMemory()
        long_term = Mock(spec=LongTermMemory)
        long_term.get_vehicle_appearances.return_value = []
        long_term.get_events.return_value = []
        
        builder = ContextBuilder(
            short_term=short_term,
            long_term=long_term
        )
        
        assert builder.short_term is not None
        assert builder.long_term is not None


class TestShortTermMemory:
    """Test short-term memory."""
    
    def test_presence_tracking(self):
        """Test object presence tracking."""
        from app.context.short_term import ShortTermMemory
        
        memory = ShortTermMemory(retention_hours=3)
        
        base_time = datetime.now(timezone.utc)
        
        # Track person appearing in parking_lot using update_presence
        memory.update_presence(
            zone="parking_lot",
            object_type="person",
            timestamp=base_time,
            frame_id="frame_001"
        )
        
        # Check presence
        presence = memory.get_presence("parking_lot", "person")
        
        assert presence is not None
    
    def test_zone_context(self):
        """Test zone context retrieval."""
        from app.context.short_term import ShortTermMemory
        
        memory = ShortTermMemory(retention_hours=3)
        
        base_time = datetime.now(timezone.utc)
        
        # Simulate person present for a few frames using update_presence
        for i in range(5):
            memory.update_presence(
                zone="parking_lot",
                object_type="person",
                timestamp=base_time + timedelta(seconds=i*30),
                frame_id=f"frame_{i:03d}"
            )
        
        # Get zone context
        context = memory.get_zone_context("parking_lot")
        assert context is not None


class TestRuleEngine:
    """Test rule engine orchestration."""
    
    def test_rule_engine_initialization(self):
        """Test rule engine initializes all rules."""
        from app.rules.rule_engine import RuleEngine
        from app.context.context_builder import ContextBuilder
        from app.context.short_term import ShortTermMemory
        from app.context.long_term import LongTermMemory
        
        # Create minimal context builder
        short_term = ShortTermMemory()
        long_term = Mock(spec=LongTermMemory)
        long_term.get_vehicle_appearances.return_value = []
        long_term.get_events.return_value = []
        
        context_builder = ContextBuilder(
            short_term=short_term,
            long_term=long_term
        )
        
        engine = RuleEngine(context_builder=context_builder)
        
        assert "loitering" in engine.rules
        assert "repeated_vehicle" in engine.rules
        assert "restricted_zone" in engine.rules
        assert "night_activity" in engine.rules
    
    def test_get_alerts(self):
        """Test getting alerts from rule engine."""
        from app.rules.rule_engine import RuleEngine
        from app.context.context_builder import ContextBuilder
        from app.context.short_term import ShortTermMemory
        from app.context.long_term import LongTermMemory
        
        # Create minimal context builder
        short_term = ShortTermMemory()
        long_term = Mock(spec=LongTermMemory)
        long_term.get_vehicle_appearances.return_value = []
        long_term.get_events.return_value = []
        
        context_builder = ContextBuilder(
            short_term=short_term,
            long_term=long_term
        )
        
        engine = RuleEngine(context_builder=context_builder)
        
        # Get alerts (should be empty initially)
        alerts = engine.get_alerts()
        assert isinstance(alerts, list)


class TestLLMAgent:
    """Test LLM agent."""
    
    def test_simulated_agent_init(self):
        """Test simulated agent initialization."""
        from app.agent.llm_agent import SimulatedLLMAgent
        
        agent = SimulatedLLMAgent()
        assert agent is not None
    
    def test_simulated_agent_alert_query(self):
        """Test simulated agent handles alert queries."""
        from app.agent.llm_agent import SimulatedLLMAgent
        
        agent = SimulatedLLMAgent()
        
        # Create test alerts
        alerts = [
            Alert(
                alert_id="alert_001",
                alert_type=AlertType.LOITERING,
                drone_id="drone_01",
                timestamp=datetime.now(timezone.utc),
                zone="parking_lot",
                description="Person loitering for 5 minutes",
                severity=Severity.MEDIUM,
                related_frames=["frame_001"]
            )
        ]
        
        response = agent.process_query(
            query="What alerts have been generated?",
            context={},
            alerts=alerts,
            frames=[]
        )
        
        assert response is not None
        assert response.query_type == QueryType.ALERT_SEARCH


class TestFrameSampler:
    """Test frame sampler utilities."""
    
    def test_frame_to_base64(self):
        """Test frame conversion to base64."""
        from app.preprocessing.frame_sampler import FrameSampler
        
        sampler = FrameSampler(output_dir="data/test/frames")
        
        # Create test frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[100:200, 100:200] = [255, 0, 0]  # Red square
        
        b64 = sampler.frame_to_base64(frame)
        
        assert b64 is not None
        assert isinstance(b64, str)
        assert len(b64) > 0
    
    def test_frame_sampler_init(self):
        """Test frame sampler initialization."""
        from app.preprocessing.frame_sampler import FrameSampler
        
        sampler = FrameSampler(
            sample_rate=1,
            output_dir="data/test/frames"
        )
        
        assert sampler.sample_rate == 1


class TestObjectFilter:
    """Test object detection filter."""
    
    def test_simulated_detection(self):
        """Test simulated object detection."""
        from app.preprocessing.object_filter import SimulatedObjectFilter
        
        filter_obj = SimulatedObjectFilter()
        
        # Create test frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        result = filter_obj.detect(frame, "frame_001")
        
        assert result is not None
        assert hasattr(result, 'detections')
        assert hasattr(result, 'objects')
        assert hasattr(result, 'object_counts')


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
