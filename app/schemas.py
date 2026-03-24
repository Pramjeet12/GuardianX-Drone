"""
Pydantic schemas for the Drone Security Agent.
Defines all data models for requests, responses, and database entities.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


# ==================== Enums ====================

class ObjectType(str, Enum):
    """Detected object types."""
    PERSON = "person"
    CAR = "car"
    TRUCK = "truck"
    MOTORCYCLE = "motorcycle"
    BICYCLE = "bicycle"
    BUS = "bus"


class AlertType(str, Enum):
    """Types of security alerts."""
    LOITERING = "loitering"
    REPEATED_VEHICLE = "repeated_vehicle"
    RESTRICTED_ZONE = "restricted_zone"
    NIGHT_ACTIVITY = "night_activity"


class Severity(str, Enum):
    """Alert severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class QueryType(str, Enum):
    """Types of user queries."""
    OBJECT_SEARCH = "object_search"
    TIME_RANGE = "time_range"
    ZONE_SEARCH = "zone_search"
    ALERT_SEARCH = "alert_search"
    SUMMARY = "summary"
    UNKNOWN = "unknown"


# ==================== Detection Schemas ====================

class BoundingBox(BaseModel):
    """Bounding box coordinates."""
    x1: int = Field(..., description="Top-left x coordinate")
    y1: int = Field(..., description="Top-left y coordinate")
    x2: int = Field(..., description="Bottom-right x coordinate")
    y2: int = Field(..., description="Bottom-right y coordinate")


class Detection(BaseModel):
    """Single object detection result."""
    class_name: str = Field(..., description="Detected object class")
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence")
    bbox: BoundingBox = Field(..., description="Bounding box coordinates")


class YOLODetectionResult(BaseModel):
    """YOLO detection results for a frame."""
    frame_id: str
    detections: List[Detection] = []
    objects: List[str] = Field(default_factory=list, description="List of detected object types")
    object_counts: Dict[str, int] = Field(default_factory=dict, description="Count of each object type")


# ==================== BLIP Schemas ====================

class BLIPRequest(BaseModel):
    """Request to BLIP server."""
    image_base64: str = Field(..., description="Base64 encoded image")


class BLIPResponse(BaseModel):
    """Response from BLIP server."""
    caption: str = Field(..., description="Generated image caption")
    objects: List[str] = Field(default_factory=list, description="Extracted objects from caption")
    success: bool = True
    error: Optional[str] = None


# ==================== Frame Schemas ====================

class FrameMetadata(BaseModel):
    """Metadata for a processed frame."""
    frame_id: str
    drone_id: str
    frame_number: int
    timestamp: datetime
    latitude: float
    longitude: float
    altitude: float
    zone: str


class ProcessedFrame(BaseModel):
    """Fully processed frame with all analysis results."""
    frame_id: str
    drone_id: str
    frame_number: int
    timestamp: datetime
    caption: Optional[str] = None
    objects: List[str] = Field(default_factory=list)
    object_counts: Dict[str, int] = Field(default_factory=dict)
    detections: List[Detection] = Field(default_factory=list)
    zone: str
    latitude: float
    longitude: float
    altitude: float
    image_path: Optional[str] = None
    text_embedding_id: Optional[str] = None
    image_embedding_ids: Dict[str, str] = Field(default_factory=dict)  # object_type -> embedding_id


# ==================== Telemetry Schemas ====================

class TelemetryRecord(BaseModel):
    """Single telemetry record."""
    timestamp: datetime
    latitude: float
    longitude: float
    altitude: float
    drone_id: Optional[str] = None


class TelemetryData(BaseModel):
    """Collection of telemetry records."""
    drone_id: str
    records: List[TelemetryRecord]
    start_time: datetime
    end_time: datetime


# ==================== Context Schemas ====================

class ObjectPresence(BaseModel):
    """Tracks presence of an object type in a zone."""
    object_type: str
    first_seen: datetime
    last_seen: datetime
    frame_ids: List[str] = Field(default_factory=list)
    count: int = 1


class ZoneContext(BaseModel):
    """Context for a specific zone."""
    zone: str
    objects: Dict[str, ObjectPresence] = Field(default_factory=dict)
    last_updated: datetime


class ShortTermContext(BaseModel):
    """Short-term context (in-memory, last 3 hours)."""
    zones: Dict[str, ZoneContext] = Field(default_factory=dict)
    start_time: datetime
    last_updated: datetime


# ==================== Alert Schemas ====================

class Alert(BaseModel):
    """Security alert."""
    alert_id: str
    alert_type: AlertType
    drone_id: str
    timestamp: datetime
    zone: str
    description: str
    severity: Severity = Severity.MEDIUM
    related_frames: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    acknowledged: bool = False
    acknowledged_at: Optional[datetime] = None


class AlertsFile(BaseModel):
    """Structure of alerts.json file."""
    alerts: List[Alert] = Field(default_factory=list)


# ==================== Query Schemas ====================

class QueryRequest(BaseModel):
    """User query request."""
    query: str = Field(..., description="Natural language query")
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    zone: Optional[str] = None
    object_type: Optional[str] = None


class FrameResult(BaseModel):
    """Single frame in query results."""
    frame_id: str
    timestamp: datetime
    zone: str
    caption: Optional[str] = None
    objects: List[str] = []
    image_path: Optional[str] = None


class QueryResponse(BaseModel):
    """Response to user query."""
    query: str
    response: str = ""
    query_type: QueryType = QueryType.UNKNOWN
    frames: List[str] = Field(default_factory=list)
    alerts: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    # Legacy fields for backward compatibility
    results: List[FrameResult] = Field(default_factory=list)
    total_count: int = 0
    explanation: Optional[str] = None


# ==================== Event Schemas ====================

class SecurityEvent(BaseModel):
    """Detected security event."""
    event_id: str
    event_type: str
    drone_id: str
    timestamp: datetime
    zone: str
    description: str
    severity: Severity = Severity.LOW
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ==================== Vehicle Tracking Schemas ====================

class VehicleAppearance(BaseModel):
    """Record of a vehicle appearance."""
    id: Optional[int] = None
    drone_id: str
    frame_id: str
    timestamp: datetime
    zone: str
    vehicle_type: str
    embedding_id: Optional[str] = None
    image_path: Optional[str] = None


class VehicleSimilarityResult(BaseModel):
    """Result of vehicle similarity search."""
    current_frame_id: str
    similar_frame_id: str
    similarity_score: float
    vehicle_type: str
    current_timestamp: datetime
    similar_timestamp: datetime
    is_same_vehicle: bool = False


# ==================== Pipeline Schemas ====================

class PipelineConfig(BaseModel):
    """Configuration for the processing pipeline."""
    drone_id: str
    video_path: str
    telemetry_path: str
    metadata_path: str
    sample_rate: int = 1  # frames per second
    yolo_confidence: float = 0.5
    enable_blip: bool = True
    enable_clip: bool = True


class PipelineStatus(BaseModel):
    """Current status of the processing pipeline."""
    drone_id: str
    is_running: bool = False
    frames_processed: int = 0
    detections_count: int = 0
    alerts_generated: int = 0
    current_timestamp: Optional[datetime] = None
    errors: List[str] = Field(default_factory=list)
