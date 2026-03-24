"""
Main pipeline for Drone Security Analyst Agent.
Orchestrates all components for video processing and alert generation.
"""

import asyncio
import logging
import signal
import sys
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Dict, Any, List
import json
import time

if sys.platform == 'win32':
    try:
        # Only wrap if stdout has a buffer and is a real terminal
        if hasattr(sys.stdout, 'buffer') and sys.stdout.isatty():
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        if hasattr(sys.stderr, 'buffer') and sys.stderr.isatty():
            sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass  # Ignore if reconfigure fails

import numpy as np
import cv2

from app.config import settings, ZONE_MAP
from app.schemas import (
    Alert, ProcessedFrame, TelemetryRecord, QueryRequest, QueryResponse, BLIPResponse
)

# Storage
from app.storage.postgres import PostgresManager, create_postgres_manager
from app.storage.chroma import ChromaManager, create_chroma_manager

# Ingestion
from app.ingestion.video_ingest import (
    VideoIngestor, SimulatedVideoIngestor
)
from app.ingestion.telemetry_ingest import (
    TelemetryIngestor, create_telemetry_ingestor
)

# Preprocessing
from app.preprocessing.frame_sampler import FrameSampler
from app.preprocessing.object_filter import (
    create_object_filter
)

# VLM Clients
from app.vlm_client.blip_client import (
    create_blip_client
)
from app.vlm_client.clip_client import (
    create_clip_client
)
from app.vlm_client.embedding_client import EmbeddingClient

# Context
from app.context.context_builder import ContextBuilder, create_context_builder

# Rules
from app.rules.rule_engine import RuleEngine, create_rule_engine

# Agent
from app.agent.llm_agent import LLMAgent, create_llm_agent

logger = logging.getLogger(__name__)


class DroneSecurityPipeline:
    """
    Main pipeline orchestrating drone security analysis.
    
    Flow:
    1. Ingest video frames at 1 FPS
    2. Get telemetry data for each frame
    3. Run YOLO detection
    4. If objects detected, get BLIP caption
    5. For vehicles, compute CLIP embeddings
    6. Store in PostgreSQL and ChromaDB
    7. Update context and evaluate rules
    8. Generate alerts and save to file
    """
    
    def __init__(
        self,
        drone_id: str = "drone_01",
        simulated: bool = True,
        video_path: Optional[str] = None,
        telemetry_path: Optional[str] = None
    ):
        """
        Initialize the pipeline.
        
        Args:
            drone_id: Drone identifier
            simulated: Use simulated components
            video_path: Path to video file (optional)
            telemetry_path: Path to telemetry CSV (optional)
        """
        self.drone_id = drone_id
        self.simulated = simulated
        self.video_path = video_path
        self.telemetry_path = telemetry_path or f"data/{drone_id}/telemetry.csv"
        self.metadata_path = f"data/{drone_id}/metadata.json"
        
        # Processing state
        self._running = False
        self._frame_count = 0
        self._start_time: Optional[datetime] = None
        self._processed_frames: List[ProcessedFrame] = []
        
        # Optimization state
        self._last_hist = None
        self._last_processed_frame: Optional[ProcessedFrame] = None
        self._last_detection_objects: Optional[List[str]] = None
        
        # Components (initialized in setup)
        self.postgres: Optional[PostgresManager] = None
        self.chroma: Optional[ChromaManager] = None
        self.video_ingestor = None
        self.telemetry_ingestor: Optional[TelemetryIngestor] = None
        self.frame_sampler: Optional[FrameSampler] = None
        self.object_filter = None
        self.blip_client = None
        self.clip_client = None
        self.embedding_client: Optional[EmbeddingClient] = None
        self.context_builder: Optional[ContextBuilder] = None
        self.rule_engine: Optional[RuleEngine] = None
        self.llm_agent = None
        
        logger.info(f"Pipeline created for {drone_id}, simulated={simulated}")
    
    async def setup(self):
        """Initialize all components."""
        logger.info("Setting up pipeline components...")
        
        # Storage
        self.postgres = create_postgres_manager(simulated=self.simulated)
        self.chroma = create_chroma_manager(simulated=self.simulated)
        
        # Video ingestion
        if self.simulated:
            self.video_ingestor = SimulatedVideoIngestor(
                drone_id=self.drone_id
            )
        else:
            self.video_ingestor = VideoIngestor(
                video_path=self.video_path,
                metadata_path=self.metadata_path
            )
        
        # Telemetry
        self.telemetry_ingestor = create_telemetry_ingestor(
            telemetry_path=self.telemetry_path,
            metadata_path=self.metadata_path,
            use_simulation=self.simulated,
            drone_id=self.drone_id
        )
        
        # Frame sampler
        self.frame_sampler = FrameSampler(
            output_dir=f"data/{self.drone_id}/frames",
            sample_rate=settings.frame_sample_rate
        )
        
        # Object detection
        self.object_filter = create_object_filter(use_simulation=self.simulated)
        
        # VLM clients
        self.blip_client = create_blip_client(use_simulation=self.simulated)
        self.clip_client = create_clip_client(use_simulation=self.simulated)
        self.embedding_client = EmbeddingClient()
        
        # Context builder
        self.context_builder = create_context_builder(
            simulated=self.simulated
        )
        
        # Rule engine
        self.rule_engine = create_rule_engine(
            context_builder=self.context_builder,
            clip_client=self.clip_client,
            chroma_manager=self.chroma,
            simulated=self.simulated
        )
        
        # LLM agent
        self.llm_agent = create_llm_agent(simulated=self.simulated)
        
        logger.info("Pipeline setup complete")
    
    async def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp: datetime
    ) -> Optional[ProcessedFrame]:
        """
        Process a single frame through the pipeline.
        
        Args:
            frame: Frame image (numpy array)
            frame_idx: Frame index
            timestamp: Frame timestamp
            
        Returns:
            ProcessedFrame if processed successfully
        """
        try:
            # Get telemetry for this timestamp
            telemetry = self.telemetry_ingestor.get_telemetry_at_time(timestamp)
            
            # get_telemetry_at_time returns (latitude, longitude, altitude, zone)
            lat, lon, alt, zone = telemetry
            
            # Generate frame ID
            frame_id = f"{self.drone_id}_frame_{frame_idx:06d}"
            
            # Run YOLO detection
            detection_result = self.object_filter.detect(frame, frame_id)
            
            # Check if any objects detected
            detected_objects = detection_result.objects
            object_counts = detection_result.object_counts
            
            if not detected_objects:
                logger.debug(f"No objects detected in frame {frame_id}")
                # Still store frame metadata
                empty_frame = ProcessedFrame(
                    frame_id=frame_id,
                    drone_id=self.drone_id,
                    frame_number=frame_idx,
                    timestamp=timestamp,
                    zone=zone,
                    latitude=lat,
                    longitude=lon,
                    altitude=alt,
                    objects=[],
                    object_counts={},
                    caption=None
                )
                self.postgres.save_frame(empty_frame)
                return None
            
            # Get BLIP caption for frame with detections
            caption = None
            if self.blip_client:
                try:
                    # BLIPClient.get_caption takes a numpy array directly
                    blip_response = await self.blip_client.get_caption(frame)
                    caption = blip_response.caption if blip_response.success else None
                    if caption:
                        print(f"\n📝 BLIP Caption (Frame {frame_idx}): {caption}")
                except Exception as e:
                    logger.warning(f"BLIP captioning failed: {e}")
                    caption = f"Scene with {', '.join(detected_objects)}"
            
            # Process detections with CLIP for re-identification (vehicles AND persons)
            clip_object_types = ['car', 'truck', 'bus', 'motorcycle', 'person']
            object_embeddings = {}
            
            for det in detection_result.detections:
                if det.class_name in clip_object_types:
                    try:
                        # Crop object from frame
                        x1, y1, x2, y2 = int(det.bbox.x1), int(det.bbox.y1), int(det.bbox.x2), int(det.bbox.y2)
                        object_crop = frame[y1:y2, x1:x2]
                        
                        if object_crop.size > 0:
                            # Get CLIP embedding for re-identification
                            embedding = self.clip_client.get_image_embedding(object_crop)
                            object_embeddings[det.class_name] = {
                                'embedding': embedding,
                                'confidence': det.confidence
                            }
                    except Exception as e:
                        logger.warning(f"Object embedding failed for {det.class_name}: {e}")
            
            # Get text embedding for caption (will be stored after rule evaluation)
            text_embedding = None
            if caption:
                text_embedding = self.embedding_client.get_embedding(caption)
            
            # Create ProcessedFrame object
            processed_frame = ProcessedFrame(
                frame_id=frame_id,
                drone_id=self.drone_id,
                frame_number=frame_idx,
                timestamp=timestamp,
                zone=zone,
                latitude=lat,
                longitude=lon,
                altitude=alt,
                objects=detected_objects,
                object_counts=object_counts,
                detections=detection_result.detections,
                caption=caption
            )
            
            # Save frame image to disk (only frames with detections)
            if detected_objects:
                self.frame_sampler.save_frame(
                    frame=frame,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    drone_id=self.drone_id
                )
            
            # Store in PostgreSQL
            self.postgres.save_frame(processed_frame)
            
            # Evaluate rules (loitering, restricted zone, night activity)
            alerts = self.rule_engine.evaluate_frame(processed_frame, timestamp)
            
            # Evaluate repeated object rule for each embedding BEFORE storing
            # This prevents matching the same frame with itself
            for object_type, object_data in object_embeddings.items():
                embedding = object_data['embedding']
                embedding_list = embedding.tolist() if hasattr(embedding, 'tolist') else embedding
                object_alert = self.rule_engine.evaluate_vehicle_embedding(
                    frame=processed_frame,
                    vehicle_type=object_type,  # Method still uses vehicle_type param name
                    vehicle_embedding=embedding_list,
                    current_time=timestamp
                )
                if object_alert:
                    alerts.append(object_alert)
            
            # Now store object embeddings in ChromaDB (after evaluation)
            for object_type, object_data in object_embeddings.items():
                embedding = object_data['embedding']
                embedding_list = embedding.tolist() if hasattr(embedding, 'tolist') else embedding
                self.chroma.add_image_embedding(
                    frame_id=frame_id,
                    embedding=embedding_list,
                    object_type=object_type,
                    metadata={
                        "object_type": object_type,
                        "confidence": object_data['confidence'],
                        "zone": zone,
                        "timestamp": timestamp.isoformat()
                    }
                )
            
            # Store text embedding in ChromaDB
            if caption and text_embedding is not None:
                text_emb_list = text_embedding.tolist() if hasattr(text_embedding, 'tolist') else text_embedding
                self.chroma.add_text_embedding(
                    frame_id=frame_id,
                    embedding=text_emb_list,
                    caption=caption,
                    metadata={
                        "objects": ", ".join(detected_objects),
                        "zone": zone,
                        "timestamp": timestamp.isoformat()
                    }
                )
            
            # Save object appearances to PostgreSQL database
            await self._save_object_appearances(
                frame_id=frame_id,
                timestamp=timestamp,
                zone=zone,
                object_embeddings=object_embeddings
            )
            
            await self._save_alerts_to_database(alerts)
            
            # Track processed frame
            self._processed_frames.append(processed_frame)
            if len(self._processed_frames) > 1000:
                self._processed_frames = self._processed_frames[-500:]
            
            return processed_frame
            
        except Exception as e:
            logger.error(f"Frame processing failed: {e}")
            return None
    
    async def _save_empty_frame(self, frame_idx: int, timestamp: datetime):
        """Save metadata for a frame with no detections."""
        try:
            telemetry = self.telemetry_ingestor.get_telemetry_at_time(timestamp)
            lat, lon, alt, zone = telemetry
            frame_id = f"{self.drone_id}_frame_{frame_idx:06d}"
            
            empty_frame = ProcessedFrame(
                frame_id=frame_id,
                drone_id=self.drone_id,
                frame_number=frame_idx,
                timestamp=timestamp,
                zone=zone,
                latitude=lat,
                longitude=lon,
                altitude=alt,
                objects=[],
                object_counts={},
                caption=None
            )
            self.postgres.save_frame(empty_frame)
        except Exception as e:
            logger.debug(f"Failed to save empty frame {frame_idx}: {e}")


    def _calculate_histogram(self, frame: np.ndarray) -> np.ndarray:
        """Calculate color histogram for visual similarity check."""
        # Convert to HSV for better color matching
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Calculate hist for Hue and Saturation
        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        return hist

    async def _save_alerts_to_database(self, alerts: List[Alert]):
        """
        Save alerts and events to database.
        Centralized method to ensure consistency.
        
        Args:
            alerts: List of alerts to save
        """
        if not alerts:
            return
        
        for alert in alerts:
            # Log the alert
            logger.warning(f"🚨 ALERT: {alert.alert_type.value} - {alert.description}")
            
            # Save alert to alerts table
            try:
                success = self.postgres.save_alert(alert)
                if success:
                    logger.info(f"✅ Alert saved: {alert.alert_id}")
                else:
                    logger.error(f"❌ Failed to save alert: {alert.alert_id}")
            except Exception as e:
                logger.error(f"❌ Exception saving alert: {e}", exc_info=True)
            
            # Save corresponding event to events table
            try:
                from app.context.long_term import long_term_memory
                
                # Extract metadata
                metadata = getattr(alert, 'metadata', {})
                
                success = long_term_memory.record_event(
                    event_type=alert.alert_type.value if hasattr(alert.alert_type, 'value') else str(alert.alert_type),
                    drone_id=alert.drone_id,
                    timestamp=alert.timestamp,
                    zone=alert.zone,
                    description=alert.description,
                    severity=alert.severity,
                    metadata=metadata
                )
                
                if success:
                    logger.info(f"✅ Event saved for alert: {alert.alert_id}")
                else:
                    logger.error(f"❌ Failed to save event for: {alert.alert_id}")
                    
            except Exception as e:
                logger.error(f"❌ Exception saving event: {e}", exc_info=True)

    async def _save_object_appearances(
        self,
        frame_id: str,
        timestamp: datetime,
        zone: str,
        object_embeddings: Dict[str, dict]
    ):
        """
        Save object appearances (vehicles and persons) to database.
        Centralized method to ensure consistency across both processing paths.
        
        Args:
            frame_id: Frame ID where object was detected
            timestamp: Detection timestamp
            zone: Zone where detected
            object_embeddings: Dict of object_type -> {embedding, confidence}
        """
        if not object_embeddings:
            return
        
        from app.context.long_term import long_term_memory
        
        # Only save vehicle appearances (persons are tracked differently in short-term memory)
        vehicle_types = ['car', 'truck', 'bus', 'motorcycle']
        
        for object_type, object_data in object_embeddings.items():
            if object_type in vehicle_types:
                try:
                    success = long_term_memory.record_vehicle_appearance(
                        drone_id=self.drone_id,
                        frame_id=frame_id,
                        timestamp=timestamp,
                        zone=zone,
                        vehicle_type=object_type,
                        embedding_id=None,  # ChromaDB handles embeddings separately
                        image_path=None
                    )
                    if success:
                        logger.info(f"✅ Vehicle appearance saved: {object_type} in {zone}")
                    else:
                        logger.error(f"❌ Failed to save vehicle appearance: {object_type}")
                except Exception as e:
                    logger.error(f"❌ Exception saving vehicle appearance: {e}", exc_info=True)


    async def _process_batch_with_async_blip(self, batch_frames: list):
        """
        Process a batch of frames with async BLIP calls.
        
        This fires all BLIP requests in parallel, dramatically reducing
        wait time compared to sequential processing.
        
        Args:
            batch_frames: List of (frame_number, frame, timestamp, detection_result) tuples
        """
        if not batch_frames:
            return
        
        # Prepare frames for batch BLIP processing
        frames_for_blip = [item[1] for item in batch_frames]  # Extract frames
        
        # Process BLIP requests (sequential mode for Colab reliability)
        logger.info(f"📸 Processing {len(frames_for_blip)} frames with BLIP...")
        blip_responses = await self.blip_client.get_captions_batch(frames_for_blip, parallel=False)
        
        # Process each frame with its BLIP response
        for i, (frame_number, frame, timestamp, detection_result) in enumerate(batch_frames):
            blip_response = blip_responses[i] if i < len(blip_responses) else None
            
            processed = await self._process_frame_with_blip_response(
                frame=frame,
                frame_idx=frame_number,
                timestamp=timestamp,
                detection_result=detection_result,
                blip_response=blip_response
            )
            
            # Update state for optimizations
            if processed:
                self._last_processed_frame = processed
                self._last_detection_objects = sorted(processed.objects)
    
    async def _process_frame_with_blip_response(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp: datetime,
        detection_result,
        blip_response
    ) -> Optional[ProcessedFrame]:
        """
        Process a frame that already has YOLO results and BLIP caption.
        
        This is used in batch processing where BLIP was called async.
        """
        try:
            # Get telemetry
            telemetry = self.telemetry_ingestor.get_telemetry_at_time(timestamp)
            lat, lon, alt, zone = telemetry
            frame_id = f"{self.drone_id}_frame_{frame_idx:06d}"
            
            detected_objects = detection_result.objects
            object_counts = detection_result.object_counts
            
            # Get caption from pre-fetched BLIP response
            caption = None
            if blip_response and blip_response.success:
                caption = blip_response.caption
                if caption:
                    print(f"\n📝 BLIP Caption (Frame {frame_idx}): {caption}")
            elif detected_objects:
                caption = f"Scene with {', '.join(detected_objects)}"
            
            # Process detections with CLIP for re-identification (vehicles AND persons)
            clip_object_types = ['car', 'truck', 'bus', 'motorcycle', 'person']
            object_embeddings = {}
            
            for det in detection_result.detections:
                if det.class_name in clip_object_types:
                    try:
                        x1, y1, x2, y2 = int(det.bbox.x1), int(det.bbox.y1), int(det.bbox.x2), int(det.bbox.y2)
                        object_crop = frame[y1:y2, x1:x2]
                        
                        if object_crop.size > 0:
                            embedding = self.clip_client.get_image_embedding(object_crop)
                            object_embeddings[det.class_name] = {
                                'embedding': embedding,
                                'confidence': det.confidence
                            }
                    except Exception as e:
                        logger.warning(f"Object embedding failed for {det.class_name}: {e}")
            
            # Get text embedding for caption
            text_embedding = None
            if caption:
                text_embedding = self.embedding_client.get_embedding(caption)
            
            # Create ProcessedFrame object
            processed_frame = ProcessedFrame(
                frame_id=frame_id,
                drone_id=self.drone_id,
                frame_number=frame_idx,
                timestamp=timestamp,
                zone=zone,
                latitude=lat,
                longitude=lon,
                altitude=alt,
                objects=detected_objects,
                object_counts=object_counts,
                detections=detection_result.detections,
                caption=caption
            )
            
            # Save frame image to disk
            if detected_objects:
                self.frame_sampler.save_frame(
                    frame=frame,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    drone_id=self.drone_id
                )
            
            # Store in PostgreSQL
            self.postgres.save_frame(processed_frame)
            
            # Evaluate rules
            alerts = self.rule_engine.evaluate_frame(processed_frame, timestamp)
            
            # Evaluate repeated object rule for each embedding
            for object_type, object_data in object_embeddings.items():
                embedding = object_data['embedding']
                embedding_list = embedding.tolist() if hasattr(embedding, 'tolist') else embedding
                object_alert = self.rule_engine.evaluate_vehicle_embedding(
                    frame=processed_frame,
                    vehicle_type=object_type,  # Method still uses vehicle_type param name
                    vehicle_embedding=embedding_list,
                    current_time=timestamp
                )
                if object_alert:
                    alerts.append(object_alert)
            
            # Store object embeddings in ChromaDB
            for object_type, object_data in object_embeddings.items():
                embedding = object_data['embedding']
                embedding_list = embedding.tolist() if hasattr(embedding, 'tolist') else embedding
                self.chroma.add_image_embedding(
                    frame_id=frame_id,
                    embedding=embedding_list,
                    object_type=object_type,
                    metadata={
                        "object_type": object_type,
                        "confidence": object_data['confidence'],
                        "zone": zone,
                        "timestamp": timestamp.isoformat()
                    }
                )
            
            # Store text embedding in ChromaDB
            if caption and text_embedding is not None:
                text_emb_list = text_embedding.tolist() if hasattr(text_embedding, 'tolist') else text_embedding
                self.chroma.add_text_embedding(
                    frame_id=frame_id,
                    embedding=text_emb_list,
                    caption=caption,
                    metadata={
                        "objects": ", ".join(detected_objects),
                        "zone": zone,
                        "timestamp": timestamp.isoformat()
                    }
                )
            
            # Save object appearances to PostgreSQL database (centralized helper)
            await self._save_object_appearances(
                frame_id=frame_id,
                timestamp=timestamp,
                zone=zone,
                object_embeddings=object_embeddings
            )
            
            await self._save_alerts_to_database(alerts)
            for alert in alerts:
                logger.warning(f"ALERT: {alert.alert_type.value} - {alert.description}")
            
            # Track processed frame
            self._processed_frames.append(processed_frame)
            if len(self._processed_frames) > 1000:
                self._processed_frames = self._processed_frames[-500:]
            
            logger.info(f"Processed frame {frame_idx}: objects={detected_objects}, zone={zone}")
            return processed_frame
            
        except Exception as e:
            logger.error(f"Batch frame processing failed: {e}")
            return None
    
    async def run(
        self,
        duration_seconds: Optional[int] = None,
        max_frames: Optional[int] = None
    ):
        """
        Run the pipeline.
        
        Args:
            duration_seconds: How long to run (None for infinite)
            max_frames: Maximum frames to process
        """
        await self.setup()
        
        self._running = True
        self._start_time = datetime.now(timezone.utc)
        self._frame_count = 0
        
        logger.info("Starting pipeline...")
        
        try:
            # For simulated mode, use async generator
            if self.simulated:
                async for frame_data in self.video_ingestor.stream_frames():
                    if not self._running:
                        break
                    
                    frame = frame_data['frame']
                    frame_idx = frame_data['frame_idx']
                    timestamp = frame_data['timestamp']
                    
                    processed = await self.process_frame(frame, frame_idx, timestamp)
                    
                    self._frame_count += 1
                    
                    if processed:
                        logger.info(
                            f"Processed frame {frame_idx}: "
                            f"objects={processed.objects}, zone={processed.zone}"
                        )
                    
                    # Check limits
                    if max_frames and self._frame_count >= max_frames:
                        logger.info(f"Reached max frames: {max_frames}")
                        break
                    
                    if duration_seconds:
                        elapsed = (datetime.now(timezone.utc) - self._start_time).total_seconds()
                        if elapsed >= duration_seconds:
                            logger.info(f"Reached duration limit: {duration_seconds}s")
                            break
            else:
                # Real video processing with optimizations:
                # Frame skipping (process every N-th sampled frame)
                
                
                if not self.video_ingestor.cap or not self.video_ingestor.cap.isOpened():
                    raise RuntimeError("Failed to open video")
                
                video_info = self.video_ingestor.get_video_info()
                total_frames = video_info.get('frame_count', 0)
                video_fps = video_info.get('fps', 30)
                
                # Calculate expected frames with skip factor
                base_samples = int(total_frames / video_fps * settings.frame_sample_rate) if video_fps > 0 else total_frames
                expected_samples = base_samples // settings.frame_skip_factor
                
                logger.info(f"Processing video: {total_frames} total frames at {video_fps} FPS")
                logger.info(f"Sampling at {settings.frame_sample_rate} FPS, skip factor {settings.frame_skip_factor}")
                logger.info(f"Expected frames to process: ~{expected_samples}")
                logger.info(f"Async BLIP batch size: {settings.async_blip_batch_size}")
                
                # Collect frames in batches for async BLIP processing
                batch_frames = []  # List of (frame_number, frame, timestamp)
                batch_yolo_results = []  # YOLO results for batch
                frame_skip_counter = 0
                
                for frame_number, frame, timestamp in self.video_ingestor.iterate_frames(
                    sample_rate=settings.frame_sample_rate
                ):
                    if not self._running:
                        break
                    
                    # Skip frames based on skip factor
                    frame_skip_counter += 1
                    if frame_skip_counter < settings.frame_skip_factor:
                        continue
                    frame_skip_counter = 0
                    
                    # === OPTIMIZATION 1: Visual Skipping ===
                    hist = self._calculate_histogram(frame)
                    visual_sim = 0.0
                    
                    if self._last_hist is not None and self._last_processed_frame:
                        visual_sim = cv2.compareHist(hist, self._last_hist, cv2.HISTCMP_CORREL)
                        
                    if visual_sim > 0.95:
                        if self._frame_count % 10 == 0:
                            logger.info(f"⏩ Visual Skip (sim: {visual_sim:.2f})")
                        
                        # Copy logic: Reuse last frame results with new timestamp
                        prev = self._last_processed_frame
                        frame_id = f"{self.drone_id}_frame_{frame_number:06d}"
                        # Get telemetry for THIS timestamp
                        lat, lon, alt, zone = self.telemetry_ingestor.get_telemetry_at_time(timestamp)
                        
                        processed_frame = prev.copy(update={
                            "frame_id": frame_id,
                            "timestamp": timestamp,
                            "frame_number": frame_number,
                            "latitude": lat,
                            "longitude": lon,
                            "altitude": alt,
                            "zone": zone
                        })
                        
                        # Save & Update Context
                        if self.postgres:
                            self.postgres.save_frame(processed_frame)
                        if self.context_builder:
                            self.context_builder.update_context_from_frame(processed_frame)
                        if self.rule_engine:
                            try:
                                alerts = self.rule_engine.evaluate_frame(processed_frame)
                                await self._save_alerts_to_database(alerts)
                            except Exception as e:
                                logger.error(f"Rule evaluation failed (visual skip): {e}")
                                
                        # Update state
                        self._last_hist = hist
                        self._last_processed_frame = processed_frame
                        self._frame_count += 1
                        continue

                    # Update history immediately for next frame comparison
                    self._last_hist = hist

                    # === Normal Processing ===
                    # Run YOLO detection (fast, do immediately)
                    detection_result = self.object_filter.detect(frame, f"{self.drone_id}_frame_{frame_number:06d}")
                    
                    # === OPTIMIZATION 2: Smart Captioning ===
                    current_objects = sorted(detection_result.objects)
                    should_caption = True
                    
                    if detection_result.objects:
                        # If objects match last processed frame (and it had a caption), reuse it
                        if (self._last_detection_objects == current_objects and 
                            self._last_processed_frame and 
                            self._last_processed_frame.caption):
                            should_caption = False
                            # logger.debug("Skipping BLIP (objects unchanged)")
                    
                    if detection_result.objects:
                        if should_caption:
                            # Has detected objects + needs caption -> Add to batch for BLIP
                            batch_frames.append((frame_number, frame, timestamp, detection_result))
                        else:
                            # Run immediately with cached caption (Skip BLIP)
                            fake_response = BLIPResponse(
                                caption=self._last_processed_frame.caption,
                                success=True,
                                objects=self._last_detection_objects or []
                            )
                            
                            processed = await self._process_frame_with_blip_response(
                                frame, frame_number, timestamp, detection_result, fake_response
                            )
                            
                            if processed:
                                self._last_processed_frame = processed
                                self._last_detection_objects = sorted(processed.objects)
                    else:
                        # No detections - save empty frame immediately
                        await self._save_empty_frame(frame_number, timestamp)
                        # Reset tracking
                        self._last_processed_frame = None
                        self._last_detection_objects = None
                    
                    self._frame_count += 1
                    
                    # Process batch when full
                    if len(batch_frames) >= settings.async_blip_batch_size:
                        await self._process_batch_with_async_blip(batch_frames)
                        batch_frames = []
                    
                    # Progress logging
                    if self._frame_count % 10 == 0:
                        logger.info(f"Progress: {self._frame_count}/{expected_samples} frames processed")
                    
                    # Check limits
                    if max_frames and self._frame_count >= max_frames:
                        logger.info(f"Reached max frames limit: {max_frames}")
                        break
                    
                    if duration_seconds:
                        elapsed = (datetime.now(timezone.utc) - self._start_time).total_seconds()
                        if elapsed >= duration_seconds:
                            logger.info(f"Reached duration limit: {duration_seconds}s")
                            break
                
                # Process remaining batch
                if batch_frames:
                    await self._process_batch_with_async_blip(batch_frames)
                
                logger.info(f"Video processing complete: {self._frame_count} frames processed")
                self.video_ingestor.close()
        
        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            raise
        
        finally:
            self._running = False
            await self.cleanup()
    
    def stop(self):
        """Stop the pipeline."""
        logger.info("Stopping pipeline...")
        self._running = False
    
    async def cleanup(self):
        """Cleanup resources."""
        logger.info("Cleaning up pipeline...")
        
        # Generate final summary
        self._generate_summary()
    
    def _generate_summary(self):
        """Generate processing summary."""
        duration = (datetime.now(timezone.utc) - self._start_time).total_seconds() if self._start_time else 0
        
        alerts = self.rule_engine.get_alerts() if self.rule_engine else []
        
        summary = {
            "drone_id": self.drone_id,
            "start_time": self._start_time.isoformat() if self._start_time else None,
            "duration_seconds": duration,
            "frames_processed": self._frame_count,
            "frames_with_detections": len(self._processed_frames),
            "total_alerts": len(alerts),
            "alerts_by_type": self.rule_engine._count_alerts_by_type() if self.rule_engine else {},
            "alerts_by_severity": self.rule_engine._count_alerts_by_severity() if self.rule_engine else {}
        }
        
        logger.info(f"Pipeline Summary: {json.dumps(summary, indent=2, default=str)}")
        
        return summary
    
    async def query(self, query_text: str) -> QueryResponse:
        """
        Process a natural language query.
        
        Args:
            query_text: User query
            
        Returns:
            QueryResponse
        """
        if not self.llm_agent:
            raise RuntimeError("LLM agent not initialized")
        
        # Get timestamp from last processed frame for context
        current_time = self._processed_frames[-1].timestamp if self._processed_frames else None
        
        # Get current context as human-readable text for LLM
        context = self.context_builder.get_context_for_llm(
            drone_id=self.drone_id,
            current_time=current_time
        )
        
        # Get recent alerts (last 10 regardless of time window)
        alerts = self.rule_engine.get_alerts(limit=10)
        
        # Get relevant frames
        frames = self._processed_frames[-50:]
        
        # Process query
        response = self.llm_agent.process_query(
            query=query_text,
            context=context,
            alerts=alerts,
            frames=frames
        )
        
        return response
    
    def get_status(self) -> Dict[str, Any]:
        """Get pipeline status."""
        return {
            "running": self._running,
            "drone_id": self.drone_id,
            "simulated": self.simulated,
            "frame_count": self._frame_count,
            "start_time": self._start_time.isoformat() if self._start_time else None,
            "processed_frames": len(self._processed_frames),
            "rule_engine_status": self.rule_engine.get_status() if self.rule_engine else None
        }


async def run_demo(duration: int = 60, max_frames: int = 100):
    """
    Run a demo of the pipeline.
    
    Args:
        duration: Duration in seconds
        max_frames: Maximum frames to process
    """
    print("\n" + "="*60)
    print("🚁 DRONE SECURITY ANALYST AGENT - DEMO")
    print("="*60 + "\n")
    
    pipeline = DroneSecurityPipeline(
        drone_id="drone_01",
        simulated=False,
        video_path="data/drone_01/video.mp4"
    )
    
    # Handle shutdown
    def signal_handler(sig, frame):
        print("\n\nShutting down...")
        pipeline.stop()
    
    signal.signal(signal.SIGINT, signal_handler)
    
    try:
        # Run pipeline
        mode = "simulated" if pipeline.simulated else "real"
        print(f"Starting {mode} pipeline for {duration} seconds...\n")
        await pipeline.run(duration_seconds=duration, max_frames=max_frames)
        
        print("\n" + "-"*60)
        print("PROCESSING COMPLETE")
        print("-"*60 + "\n")
        
        # Show alerts
        alerts = pipeline.rule_engine.get_alerts()
        if alerts:
            print(f"📢 Generated {len(alerts)} alerts:\n")
            for alert in alerts[:10]:
                severity_emoji = {
                    'critical': '🚨',
                    'high': '⚠️',
                    'medium': '📌',
                    'low': 'ℹ️'
                }
                emoji = severity_emoji.get(alert.severity.value, '•')
                print(f"{emoji} [{alert.severity.value.upper()}] {alert.alert_type.value}")
                print(f"   {alert.description}")
                print(f"   Zone: {alert.zone}, Time: {alert.timestamp.strftime('%H:%M:%S')}")
                print()
        else:
            print("✅ No alerts generated\n")
        
        # Interactive query mode
        print("\n" + "="*60)
        print("QUERY MODE")
        print("Enter queries about the surveillance data.")
        print("Type 'quit' to exit.")
        print("="*60 + "\n")
        
        while True:
            try:
                query = input("\n🔍 Query: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not query:
                    continue
                
                response = await pipeline.query(query)
                print(f"\n📋 Response:\n{response.response}")
                
                if response.frames:
                    print(f"\n📷 Related frames: {', '.join(response.frames[:5])}")
                
                if response.alerts:
                    print(f"🚨 Related alerts: {', '.join(response.alerts[:5])}")
                    
            except EOFError:
                break
            except Exception as e:
                print(f"❌ Error: {e}")
        
        print("\n👋 Goodbye!\n")
        
    except Exception as e:
        logger.error(f"Demo error: {e}")
        raise


async def main():
    """Main entry point with command-line argument parsing."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Drone Security Analyst Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m app.main --server                    # Run processing server
  python -m app.main --query                     # Run query panel only
  python -m app.main --server --query            # Both server and query
  python -m app.main --simulated --max-frames 50 # Process simulated video (demo)
  python -m app.main --video data/drone_01/video.mp4  # Process specific video
        """
    )
    
    # Mode selection
    mode_group = parser.add_argument_group("Mode Selection")
    mode_group.add_argument(
        "--server", 
        action="store_true",
        help="Run as processing server (watches for new videos)"
    )
    mode_group.add_argument(
        "--query", 
        action="store_true",
        help="Run query panel only (reads from existing database)"
    )
    
    # Server options
    server_group = parser.add_argument_group("Server Options")
    server_group.add_argument(
        "--watch-dir",
        type=str,
        default="data",
        help="Directory to watch for drone video folders (default: data)"
    )
    server_group.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of parallel processing workers (default: 2)"
    )
    
    # Processing options
    proc_group = parser.add_argument_group("Processing Options")
    proc_group.add_argument(
        "--simulated",
        action="store_true",
        help="Use simulated components (for testing)"
    )
    proc_group.add_argument(
        "--video",
        type=str,
        help="Path to specific video file to process"
    )
    proc_group.add_argument(
        "--drone-id",
        type=str,
        default="drone_01",
        help="Drone identifier (default: drone_01)"
    )
    proc_group.add_argument(
        "--max-frames",
        type=int,
        help="Maximum number of frames to process"
    )
    proc_group.add_argument(
        "--duration",
        type=int,
        help="Processing duration in seconds"
    )
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Import server module
    from app.server import (
        run_server_mode, 
        run_query_mode, 
        run_both_mode
    )
    
    # Determine which mode to run
    if args.server and args.query:
        # Run both server and query panel
        await run_both_mode(
            watch_dir=args.watch_dir,
            simulated=args.simulated,
            max_workers=args.workers
        )
    elif args.server:
        # Run server only
        await run_server_mode(
            watch_dir=args.watch_dir,
            simulated=args.simulated,
            max_workers=args.workers
        )
    elif args.query:
        # Run query panel only
        await run_query_mode(simulated=args.simulated)
    elif args.video or args.simulated:
        # Process specific video or run simulation (original behavior)
        await run_demo(
            duration=args.duration or 60,
            max_frames=args.max_frames or 50
        )
    else:
        # Default: show help
        parser.print_help()
        print("\n" + "="*60)
        print("Quick Start:")
        print("  python -m app.main --server        # Start processing server")
        print("  python -m app.main --query         # Start query panel")
        print("  python -m app.main --simulated     # Run demo simulation")
        print("="*60)


if __name__ == "__main__":
    asyncio.run(main())

