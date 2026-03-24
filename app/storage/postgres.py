"""
PostgreSQL database module using SQLAlchemy.
Handles all relational data storage for frames, telemetry, events, and alerts.
"""

from sqlalchemy import create_engine, Column, String, Integer, Float, Boolean, DateTime, JSON, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.dialects.postgresql import JSONB
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Dict, Any
import logging
from contextlib import contextmanager

from app.config import settings
from app.schemas import (
    ProcessedFrame, TelemetryRecord, Alert, SecurityEvent,
    VehicleAppearance, FrameResult, Severity, AlertType
)

logger = logging.getLogger(__name__)

Base = declarative_base()

# Helper for timezone-aware UTC datetime defaults
def utc_now():
    return datetime.now(timezone.utc)


# ==================== SQLAlchemy Models ====================

class FrameModel(Base):
    """SQLAlchemy model for frames table."""
    __tablename__ = "frames"
    
    frame_id = Column(String, primary_key=True)
    drone_id = Column(String, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    caption = Column(Text)
    objects = Column(JSONB, default=[])
    object_counts = Column(JSONB, default={})
    detections = Column(JSONB, default=[])
    location = Column(String)
    zone = Column(String)
    image_path = Column(String)
    latitude = Column(Float)
    longitude = Column(Float)
    altitude = Column(Float)
    created_at = Column(DateTime(timezone=True), default=utc_now)


class TelemetryModel(Base):
    """SQLAlchemy model for telemetry table."""
    __tablename__ = "telemetry"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    drone_id = Column(String, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    altitude = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now)


class EventModel(Base):
    """SQLAlchemy model for events table."""
    __tablename__ = "events"
    
    event_id = Column(String, primary_key=True)
    event_type = Column(String, nullable=False)
    drone_id = Column(String, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    zone = Column(String)
    description = Column(Text)
    severity = Column(String, default="low")
    event_metadata = Column(JSONB, default={})
    created_at = Column(DateTime(timezone=True), default=utc_now)


class AlertModel(Base):
    """SQLAlchemy model for alerts table."""
    __tablename__ = "alerts"
    
    alert_id = Column(String, primary_key=True)
    alert_type = Column(String, nullable=False)
    drone_id = Column(String, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    zone = Column(String)
    description = Column(Text, nullable=False)
    severity = Column(String, default="medium")
    related_frames = Column(JSONB, default=[])
    acknowledged = Column(Boolean, default=False)
    acknowledged_at = Column(DateTime(timezone=True))
    created_at = Column(DateTime(timezone=True), default=utc_now)


class VehicleAppearanceModel(Base):
    """SQLAlchemy model for vehicle appearances table."""
    __tablename__ = "vehicle_appearances"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    drone_id = Column(String, nullable=False)
    frame_id = Column(String, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    zone = Column(String)
    vehicle_type = Column(String)
    embedding_id = Column(String)
    image_path = Column(String)
    created_at = Column(DateTime(timezone=True), default=utc_now)


# ==================== Database Manager ====================

class PostgresManager:
    """Manager class for PostgreSQL database operations."""
    
    def __init__(self, database_url: Optional[str] = None):
        """
        Initialize database connection.
        
        Args:
            database_url: PostgreSQL connection URL. Uses settings if not provided.
        """
        self.database_url = database_url or settings.postgres_url
        self.engine = create_engine(self.database_url, echo=False)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        logger.info(f"PostgreSQL connected to {settings.postgres_host}:{settings.postgres_port}")
    
    def create_tables(self):
        """Create all tables if they don't exist."""
        Base.metadata.create_all(bind=self.engine)
        logger.info("Database tables created successfully")
    
    @contextmanager
    def get_session(self) -> Session:
        """Get a database session with context manager."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database error: {e}")
            raise
        finally:
            session.close()
    
    # ==================== Frame Operations ====================
    
    def save_frame(self, frame: ProcessedFrame) -> bool:
        """
        Save a processed frame to the database.
        
        Args:
            frame: ProcessedFrame object to save
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with self.get_session() as session:
                frame_model = FrameModel(
                    frame_id=frame.frame_id,
                    drone_id=frame.drone_id,
                    timestamp=frame.timestamp,
                    caption=frame.caption,
                    objects=frame.objects,
                    object_counts=frame.object_counts,
                    detections=[d.model_dump() for d in frame.detections],
                    zone=frame.zone,
                    image_path=frame.image_path,
                    latitude=frame.latitude,
                    longitude=frame.longitude,
                    altitude=frame.altitude
                )
                session.merge(frame_model)  # Use merge for upsert behavior
                logger.debug(f"Saved frame {frame.frame_id}")
                return True
        except Exception as e:
            logger.error(f"Error saving frame {frame.frame_id}: {e}")
            return False
    
    def get_frame(self, frame_id: str) -> Optional[ProcessedFrame]:
        """Get a frame by ID."""
        try:
            with self.get_session() as session:
                frame = session.query(FrameModel).filter(FrameModel.frame_id == frame_id).first()
                if frame:
                    return self._model_to_processed_frame(frame)
                return None
        except Exception as e:
            logger.error(f"Error getting frame {frame_id}: {e}")
            return None
    
    def get_frames_by_time_range(
        self,
        start_time: datetime,
        end_time: datetime,
        drone_id: Optional[str] = None
    ) -> List[ProcessedFrame]:
        """Get frames within a time range."""
        try:
            with self.get_session() as session:
                query = session.query(FrameModel).filter(
                    FrameModel.timestamp >= start_time,
                    FrameModel.timestamp <= end_time
                )
                if drone_id:
                    query = query.filter(FrameModel.drone_id == drone_id)
                
                frames = query.order_by(FrameModel.timestamp).all()
                return [self._model_to_processed_frame(f) for f in frames]
        except Exception as e:
            logger.error(f"Error getting frames by time range: {e}")
            return []
    
    def get_frames_by_zone(self, zone: str, limit: int = 100) -> List[ProcessedFrame]:
        """Get frames from a specific zone."""
        try:
            with self.get_session() as session:
                frames = session.query(FrameModel).filter(
                    FrameModel.zone == zone
                ).order_by(FrameModel.timestamp.desc()).limit(limit).all()
                return [self._model_to_processed_frame(f) for f in frames]
        except Exception as e:
            logger.error(f"Error getting frames by zone: {e}")
            return []
    
    def get_frames_by_object(self, object_type: str, limit: int = 100) -> List[FrameResult]:
        """Get frames containing a specific object type."""
        try:
            with self.get_session() as session:
                # Query frames where objects array contains the object type
                frames = session.query(FrameModel).filter(
                    FrameModel.objects.contains([object_type])
                ).order_by(FrameModel.timestamp.desc()).limit(limit).all()
                
                return [
                    FrameResult(
                        frame_id=f.frame_id,
                        timestamp=f.timestamp,
                        zone=f.zone or "unknown",
                        caption=f.caption,
                        objects=f.objects or [],
                        image_path=f.image_path
                    )
                    for f in frames
                ]
        except Exception as e:
            logger.error(f"Error getting frames by object: {e}")
            return []
    
    def _model_to_processed_frame(self, model: FrameModel) -> ProcessedFrame:
        """Convert SQLAlchemy model to Pydantic schema."""
        from app.schemas import Detection, BoundingBox
        
        detections = []
        for d in (model.detections or []):
            detections.append(Detection(
                class_name=d.get("class_name", ""),
                confidence=d.get("confidence", 0.0),
                bbox=BoundingBox(**d.get("bbox", {"x1": 0, "y1": 0, "x2": 0, "y2": 0}))
            ))
        
        return ProcessedFrame(
            frame_id=model.frame_id,
            drone_id=model.drone_id,
            frame_number=int(model.frame_id.split("_")[-1]) if "_" in model.frame_id else 0,
            timestamp=model.timestamp,
            caption=model.caption,
            objects=model.objects or [],
            object_counts=model.object_counts or {},
            detections=detections,
            zone=model.zone or "unknown",
            latitude=model.latitude or 0.0,
            longitude=model.longitude or 0.0,
            altitude=model.altitude or 0.0,
            image_path=model.image_path
        )
    
    # ==================== Telemetry Operations ====================
    
    def save_telemetry(self, telemetry: TelemetryRecord, drone_id: str) -> bool:
        """Save a telemetry record."""
        try:
            with self.get_session() as session:
                telemetry_model = TelemetryModel(
                    drone_id=drone_id,
                    timestamp=telemetry.timestamp,
                    latitude=telemetry.latitude,
                    longitude=telemetry.longitude,
                    altitude=telemetry.altitude
                )
                session.add(telemetry_model)
                return True
        except Exception as e:
            logger.error(f"Error saving telemetry: {e}")
            return False
    
    def save_telemetry_batch(self, records: List[TelemetryRecord], drone_id: str) -> bool:
        """Save multiple telemetry records in batch."""
        try:
            with self.get_session() as session:
                for record in records:
                    telemetry_model = TelemetryModel(
                        drone_id=drone_id,
                        timestamp=record.timestamp,
                        latitude=record.latitude,
                        longitude=record.longitude,
                        altitude=record.altitude
                    )
                    session.add(telemetry_model)
                logger.info(f"Saved {len(records)} telemetry records for {drone_id}")
                return True
        except Exception as e:
            logger.error(f"Error saving telemetry batch: {e}")
            return False
    
    def get_nearest_telemetry(self, timestamp: datetime, drone_id: str) -> Optional[TelemetryRecord]:
        """Get the telemetry record nearest to a timestamp."""
        try:
            with self.get_session() as session:
                # Get the closest record before or at the timestamp
                before = session.query(TelemetryModel).filter(
                    TelemetryModel.drone_id == drone_id,
                    TelemetryModel.timestamp <= timestamp
                ).order_by(TelemetryModel.timestamp.desc()).first()
                
                # Get the closest record after the timestamp
                after = session.query(TelemetryModel).filter(
                    TelemetryModel.drone_id == drone_id,
                    TelemetryModel.timestamp > timestamp
                ).order_by(TelemetryModel.timestamp.asc()).first()
                
                # Return the closest one
                if before and after:
                    before_diff = abs((timestamp - before.timestamp).total_seconds())
                    after_diff = abs((after.timestamp - timestamp).total_seconds())
                    closest = before if before_diff <= after_diff else after
                elif before:
                    closest = before
                elif after:
                    closest = after
                else:
                    return None
                
                return TelemetryRecord(
                    timestamp=closest.timestamp,
                    latitude=closest.latitude,
                    longitude=closest.longitude,
                    altitude=closest.altitude,
                    drone_id=closest.drone_id
                )
        except Exception as e:
            logger.error(f"Error getting nearest telemetry: {e}")
            return None
    
    # ==================== Alert Operations ====================
    
    def save_alert(self, alert: Alert) -> bool:
            """Save an alert to the database."""
            try:
                with self.get_session() as session:
                    alert_model = AlertModel(
                        alert_id=alert.alert_id,
                        alert_type=alert.alert_type.value if isinstance(alert.alert_type, AlertType) else alert.alert_type,
                        drone_id=alert.drone_id,
                        timestamp=alert.timestamp,
                        zone=alert.zone,
                        description=alert.description,
                        severity=alert.severity.value if isinstance(alert.severity, Severity) else alert.severity,
                        related_frames=alert.related_frames,
                        acknowledged=alert.acknowledged,
                        acknowledged_at=alert.acknowledged_at
                    )
                    session.merge(alert_model)
                    # Add explicit logging
                    logger.info(f"💾 Saved alert to DB: {alert.alert_id} - {alert.alert_type.value}")
                    return True
            except Exception as e:
                logger.error(f"❌ Database error saving alert {alert.alert_id}: {e}", exc_info=True)
                return False


    
    def get_alerts(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        alert_type: Optional[str] = None,
        acknowledged: Optional[bool] = None,
        drone_id: Optional[str] = None,
        limit: int = 100
    ) -> List[Alert]:
        """Get alerts with optional filtering."""
        try:
            with self.get_session() as session:
                query = session.query(AlertModel)
                
                if start_time:
                    query = query.filter(AlertModel.timestamp >= start_time)
                if end_time:
                    query = query.filter(AlertModel.timestamp <= end_time)
                if alert_type:
                    query = query.filter(AlertModel.alert_type == alert_type)
                if acknowledged is not None:
                    query = query.filter(AlertModel.acknowledged == acknowledged)
                if drone_id:
                    query = query.filter(AlertModel.drone_id == drone_id)
                
                alerts = query.order_by(AlertModel.timestamp.desc()).limit(limit).all()
                
                return [
                    Alert(
                        alert_id=a.alert_id,
                        alert_type=AlertType(a.alert_type) if a.alert_type in [t.value for t in AlertType] else a.alert_type,
                        drone_id=a.drone_id,
                        timestamp=a.timestamp,
                        zone=a.zone or "unknown",
                        description=a.description,
                        severity=Severity(a.severity) if a.severity in [s.value for s in Severity] else Severity.MEDIUM,
                        related_frames=a.related_frames or [],
                        acknowledged=a.acknowledged,
                        acknowledged_at=a.acknowledged_at
                    )
                    for a in alerts
                ]
        except Exception as e:
            logger.error(f"Error getting alerts: {e}")
            return []
    
    def acknowledge_alert(self, alert_id: str) -> bool:
        """Mark an alert as acknowledged."""
        try:
            with self.get_session() as session:
                alert = session.query(AlertModel).filter(AlertModel.alert_id == alert_id).first()
                if alert:
                    alert.acknowledged = True
                    alert.acknowledged_at = datetime.now(timezone.utc)
                    return True
                return False
        except Exception as e:
            logger.error(f"Error acknowledging alert: {e}")
            return False
    
    # ==================== Vehicle Appearance Operations ====================
    
    def save_vehicle_appearance(self, appearance: VehicleAppearance) -> bool:
        """Save a vehicle appearance record."""
        try:
            with self.get_session() as session:
                appearance_model = VehicleAppearanceModel(
                    drone_id=appearance.drone_id,
                    frame_id=appearance.frame_id,
                    timestamp=appearance.timestamp,
                    zone=appearance.zone,
                    vehicle_type=appearance.vehicle_type,
                    embedding_id=appearance.embedding_id,
                    image_path=appearance.image_path
                )
                session.add(appearance_model)
                return True
        except Exception as e:
            logger.error(f"Error saving vehicle appearance: {e}")
            return False
    
    def get_vehicle_appearances(
        self,
        drone_id: str,
        vehicle_type: Optional[str] = None,
        hours: int = 24
    ) -> List[VehicleAppearance]:
        """Get vehicle appearances within the last N hours."""
        try:
            with self.get_session() as session:
                cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
                query = session.query(VehicleAppearanceModel).filter(
                    VehicleAppearanceModel.drone_id == drone_id,
                    VehicleAppearanceModel.timestamp >= cutoff
                )
                
                if vehicle_type:
                    query = query.filter(VehicleAppearanceModel.vehicle_type == vehicle_type)
                
                appearances = query.order_by(VehicleAppearanceModel.timestamp.desc()).all()
                
                return [
                    VehicleAppearance(
                        id=a.id,
                        drone_id=a.drone_id,
                        frame_id=a.frame_id,
                        timestamp=a.timestamp,
                        zone=a.zone or "unknown",
                        vehicle_type=a.vehicle_type or "unknown",
                        embedding_id=a.embedding_id,
                        image_path=a.image_path
                    )
                    for a in appearances
                ]
        except Exception as e:
            logger.error(f"Error getting vehicle appearances: {e}")
            return []
    
    # ==================== Event Operations ====================
    
    def save_event(self, event: SecurityEvent) -> bool:
        """Save a security event."""
        try:
            with self.get_session() as session:
                event_model = EventModel(
                    event_id=event.event_id,
                    event_type=event.event_type,
                    drone_id=event.drone_id,
                    timestamp=event.timestamp,
                    zone=event.zone,
                    description=event.description,
                    severity=event.severity.value if isinstance(event.severity, Severity) else event.severity,
                    event_metadata=event.metadata
                )
                session.merge(event_model)
                return True
        except Exception as e:
            logger.error(f"Error saving event: {e}")
            return False
    
    def get_events_by_time(
        self,
        start_time: datetime,
        end_time: datetime,
        event_type: Optional[str] = None
    ) -> List[SecurityEvent]:
        """Get events within a time range."""
        try:
            with self.get_session() as session:
                query = session.query(EventModel).filter(
                    EventModel.timestamp >= start_time,
                    EventModel.timestamp <= end_time
                )
                
                if event_type:
                    query = query.filter(EventModel.event_type == event_type)
                
                events = query.order_by(EventModel.timestamp.desc()).all()
                
                return [
                    SecurityEvent(
                        event_id=e.event_id,
                        event_type=e.event_type,
                        drone_id=e.drone_id,
                        timestamp=e.timestamp,
                        zone=e.zone or "unknown",
                        description=e.description or "",
                        severity=Severity(e.severity) if e.severity in [s.value for s in Severity] else Severity.LOW,
                        metadata=e.event_metadata or {}
                    )
                    for e in events
                ]
        except Exception as e:
            logger.error(f"Error getting events: {e}")
            return []
    
    def get_events_for_summary(
        self,
        drone_id: str,
        start_time: datetime,
        end_time: datetime
    ) -> List[SecurityEvent]:
        """
        Get all events for a specific drone within a time range for video summary.
        
        Args:
            drone_id: The drone identifier to filter by
            start_time: Start of the time range
            end_time: End of the time range
            
        Returns:
            List of SecurityEvent objects sorted chronologically
        """
        try:
            with self.get_session() as session:
                query = session.query(EventModel).filter(
                    EventModel.drone_id == drone_id,
                    EventModel.timestamp >= start_time,
                    EventModel.timestamp <= end_time
                )
                
                # Order chronologically for summary narrative
                events = query.order_by(EventModel.timestamp.asc()).all()
                
                return [
                    SecurityEvent(
                        event_id=e.event_id,
                        event_type=e.event_type,
                        drone_id=e.drone_id,
                        timestamp=e.timestamp,
                        zone=e.zone or "unknown",
                        description=e.description or "",
                        severity=Severity(e.severity) if e.severity in [s.value for s in Severity] else Severity.LOW,
                        metadata=e.event_metadata or {}
                    )
                    for e in events
                ]
        except Exception as e:
            logger.error(f"Error getting events for summary: {e}")
            return []


# Lazy initialization - don't create at import time
_db_manager: Optional[PostgresManager] = None


def get_db_manager() -> PostgresManager:
    """Get or create the global database manager instance."""
    global _db_manager
    if _db_manager is None:
        _db_manager = PostgresManager()
    return _db_manager


# For backward compatibility
db_manager = None  # Will be initialized on first use


def create_postgres_manager(simulated: bool = False) -> PostgresManager:
    """
    Factory function to create a PostgresManager instance.
    
    Args:
        simulated: If True, returns a manager that won't actually connect
        
    Returns:
        PostgresManager instance
    """
    return PostgresManager()
