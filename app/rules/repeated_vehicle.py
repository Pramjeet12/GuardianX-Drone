"""
Repeated vehicle detection rule.
Detects when a similar vehicle appears multiple times within a time window.
Uses CLIP image embeddings for visual similarity comparison.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any, List
import logging

from app.config import settings
from app.schemas import Alert, AlertType, Severity, VehicleAppearance
from app.storage.chroma import ChromaManager

logger = logging.getLogger(__name__)


class RepeatedVehicleRule:
    """
    Rule for detecting repeated vehicle/person appearances.
    
    Triggers when:
    - A vehicle or person is detected
    - A visually similar object was seen earlier (using CLIP embeddings)
    - Similarity score exceeds threshold
    
    Includes embedding-based deduplication to prevent duplicate alerts
    for the same object appearing in consecutive frames.
    """
    
    # Object types that support re-identification
    SUPPORTED_TYPES = ['car', 'truck', 'bus', 'motorcycle', 'person']
    
    def __init__(
        self,
        similarity_threshold: float = None,
        time_window_hours: int = 24,
        cooldown_minutes: float = 30.0,
        dedup_similarity_threshold: float = 0.90
    ):
        """
        Initialize repeated vehicle/person rule.
        
        Args:
            similarity_threshold: CLIP similarity threshold for matching
            time_window_hours: How far back to look for matches
            cooldown_minutes: Cooldown between alerts for same object type
            dedup_similarity_threshold: Threshold for skipping duplicate alerts (same object in consecutive frames)
        """
        self.similarity_threshold = similarity_threshold or settings.clip_similarity_threshold
        self.time_window_hours = time_window_hours
        self.cooldown_minutes = cooldown_minutes
        self.dedup_similarity_threshold = dedup_similarity_threshold
        
        # Track alerts to prevent duplicates
        self._last_alert_time: Dict[str, datetime] = {}  # key -> last alert time
        self._last_alerted_embeddings: Dict[str, List[float]] = {}  # key -> last alerted embedding
        
        logger.info(
            f"Repeated object rule initialized: "
            f"similarity={self.similarity_threshold}, "
            f"window={time_window_hours}h, "
            f"dedup_threshold={dedup_similarity_threshold}"
        )
    
    def evaluate(
        self,
        object_type: str,
        current_embedding: List[float],
        current_frame_id: str,
        current_timestamp: datetime,
        zone: str,
        drone_id: str,
        chroma: ChromaManager
    ) -> Optional[Alert]:
        """
        Evaluate if a similar object (vehicle/person) has been seen before.
        
        Args:
            object_type: Type of detected object (car, truck, person, etc.)
            current_embedding: CLIP embedding of current object
            current_frame_id: Current frame ID
            current_timestamp: Current timestamp
            zone: Current zone
            drone_id: Drone identifier
            chroma: ChromaDB manager for similarity search
            
        Returns:
            Alert if similar object found, None otherwise
        """
        # Check cooldown
        cooldown_key = f"{object_type}_{zone}"
        if not self._check_cooldown(cooldown_key, current_timestamp):
            return None
        
        # Check embedding-based deduplication (prevent duplicate alerts for same object)
        if not self._check_embedding_dedup(cooldown_key, current_embedding):
            logger.debug(f"Skipping duplicate alert for {object_type} in {zone} (same object)")
            return None
        
        # Search for similar objects in ChromaDB
        similar_result = chroma.check_vehicle_similarity(
            query_embedding=current_embedding,
            vehicle_type=object_type,
            similarity_threshold=self.similarity_threshold
        )
        
        if not similar_result:
            return None
        
        # Verify the match is within time window
        similar_timestamp_str = similar_result.get("timestamp", "")
        if similar_timestamp_str:
            try:
                if isinstance(similar_timestamp_str, str):
                    similar_timestamp = datetime.fromisoformat(similar_timestamp_str)
                else:
                    similar_timestamp = similar_timestamp_str
                
                time_diff = current_timestamp - similar_timestamp
                if time_diff > timedelta(hours=self.time_window_hours):
                    return None
            except (ValueError, TypeError):
                pass  # If timestamp parsing fails, still proceed
        
        # Don't match same frame
        if similar_result.get("frame_id") == current_frame_id:
            return None
        
        # Update cooldown and embedding cache
        self._last_alert_time[cooldown_key] = current_timestamp
        self._last_alerted_embeddings[cooldown_key] = current_embedding
        
        # Generate alert
        similarity = similar_result.get("similarity", similar_result.get("distance", 0))
        if isinstance(similarity, float) and similarity < 0.5:
            # Convert distance to similarity
            similarity = 1 - similarity
        
        # Determine severity: MEDIUM for person (more concerning), LOW for vehicles
        alert_severity = Severity.MEDIUM if object_type == 'person' else Severity.LOW
        
        import uuid
        alert = Alert(
            alert_id=f"alert_{uuid.uuid4().hex[:12]}",
            alert_type=AlertType.REPEATED_VEHICLE,
            drone_id=drone_id,
            timestamp=current_timestamp,
            zone=zone,
            description=self._format_description(
                object_type, zone, similarity, similar_result
            ),
            severity=alert_severity,
            related_frames=[similar_result.get("frame_id", ""), current_frame_id],
            metadata={
                "object_type": object_type,
                "similarity_score": round(similarity, 3),
                "previous_frame_id": similar_result.get("frame_id"),
                "previous_zone": similar_result.get("zone", "unknown"),
                "time_window_hours": self.time_window_hours
            }
        )
        
        logger.info(f"REPEATED {'PERSON' if object_type == 'person' else 'VEHICLE'} ALERT: {alert.description}")
        
        return alert
    
    def evaluate_from_appearances(
        self,
        vehicle_type: str,
        appearances: List[VehicleAppearance],
        drone_id: str,
        min_appearances: int = 2,
        current_time: Optional[datetime] = None
    ) -> Optional[Alert]:
        """
        Evaluate based on appearance count (without embeddings).
        
        Args:
            vehicle_type: Vehicle type
            appearances: List of appearances
            drone_id: Drone identifier
            min_appearances: Minimum appearances to trigger
            current_time: Current time
            
        Returns:
            Alert if threshold met
        """
        current = current_time or datetime.now(timezone.utc)
        
        if len(appearances) < min_appearances:
            return None
        
        # Check cooldown
        cooldown_key = f"{vehicle_type}_count"
        if not self._check_cooldown(cooldown_key, current):
            return None
        
        # Update cooldown
        self._last_alert_time[cooldown_key] = current
        
        # Get zones where vehicle appeared
        zones = list(set(a.zone for a in appearances))
        
        import uuid
        alert = Alert(
            alert_id=f"alert_{uuid.uuid4().hex[:12]}",
            alert_type=AlertType.REPEATED_VEHICLE,
            drone_id=drone_id,
            timestamp=current,
            zone=appearances[0].zone,
            description=(
                f"{vehicle_type.title()} detected {len(appearances)} times today. "
                f"Zones: {', '.join(zones)}."
            ),
            severity=Severity.LOW,
            related_frames=[a.frame_id for a in appearances[:5]],
            metadata={
                "vehicle_type": vehicle_type,
                "appearance_count": len(appearances),
                "zones": zones
            }
        )
        
        return alert
    
    def _check_cooldown(self, key: str, current_time: datetime) -> bool:
        """Check if enough time has passed since last alert."""
        if key not in self._last_alert_time:
            return True
        
        elapsed = (current_time - self._last_alert_time[key]).total_seconds() / 60
        return elapsed >= self.cooldown_minutes
    
    def _check_embedding_dedup(self, key: str, current_embedding: List[float]) -> bool:
        """
        Check if current embedding is different enough from last alerted embedding.
        
        This prevents duplicate alerts when the same object appears in consecutive frames.
        
        Args:
            key: Cooldown key (object_type_zone)
            current_embedding: Current object's CLIP embedding
            
        Returns:
            True if should proceed with alert, False if too similar (duplicate)
        """
        if key not in self._last_alerted_embeddings:
            return True  # No previous embedding, proceed
        
        last_embedding = self._last_alerted_embeddings[key]
        similarity = self._compute_cosine_similarity(current_embedding, last_embedding)
        
        if similarity > self.dedup_similarity_threshold:
            # Too similar to last alerted object, skip to prevent duplicate
            return False
        
        return True  # Different enough, proceed
    
    def _compute_cosine_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            
        Returns:
            Cosine similarity (0-1)
        """
        import numpy as np
        
        try:
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return float(dot_product / (norm1 * norm2))
        except Exception:
            return 0.0  # If computation fails, treat as different
    
    def _format_description(
        self,
        object_type: str,
        zone: str,
        similarity: float,
        similar_result: Dict[str, Any]
    ) -> str:
        """Format alert description."""
        previous_zone = similar_result.get("zone", "unknown")
        
        if object_type == 'person':
            return (
                f"Same person detected at {zone}. "
                f"Previously seen at {previous_zone}. "
                f"Similarity: {similarity:.1%}."
            )
        else:
            return (
                f"Visually similar {object_type} detected at {zone}. "
                f"Previously seen at {previous_zone}. "
                f"Similarity: {similarity:.1%}."
            )

    
    def reset_cooldown(self, key: Optional[str] = None):
        """Reset cooldown."""
        if key:
            self._last_alert_time.pop(key, None)
        else:
            self._last_alert_time.clear()
    
    def get_status(self) -> Dict[str, Any]:
        """Get rule status."""
        return {
            "rule": "repeated_vehicle",
            "similarity_threshold": self.similarity_threshold,
            "time_window_hours": self.time_window_hours,
            "cooldown_minutes": self.cooldown_minutes,
            "active_cooldowns": list(self._last_alert_time.keys())
        }
