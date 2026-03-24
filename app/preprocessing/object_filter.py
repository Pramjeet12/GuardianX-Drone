"""
Object detection filter using YOLOv8.
Detects objects of interest in video frames.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
from pathlib import Path

from app.config import settings, YOLO_CLASSES_OF_INTEREST
from app.schemas import Detection, BoundingBox, YOLODetectionResult

logger = logging.getLogger(__name__)


class ObjectFilter:
    """
    Object detection filter using YOLOv8-Nano.
    Detects persons, vehicles, and other objects of interest.
    """
    
    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = None,
        classes_of_interest: Optional[Dict[int, str]] = None
    ):
        """
        Initialize YOLOv8 object detector.
        
        Args:
            model_name: YOLO model to use (default: yolov8n.pt for nano)
            confidence_threshold: Minimum confidence for detections
            classes_of_interest: Dictionary mapping class IDs to names
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold or settings.yolo_confidence_threshold
        self.classes_of_interest = classes_of_interest or YOLO_CLASSES_OF_INTEREST
        self.model = None
        
        # Load model
        self._load_model()
    
    def _load_model(self):
        """Load YOLOv8 model."""
        try:
            from ultralytics import YOLO
            import torch
            
            # Check for available device
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading YOLO model on device: {device}")
            
            self.model = YOLO(self.model_name)
            
            # Explicitly force load explicitly to avoid meta tensor issues
            # passing verbose=False helps verify it's working immediately
            self.model.to(device)
            
            # Run a dummy inference to ensure weights are actually loaded
            # This triggers the actual weight loading from disk/meta
            dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model(dummy_frame, verbose=False)
            
            logger.info(f"Loaded YOLO model: {self.model_name}")
            
            # Log available classes we're interested in
            logger.info(f"Detecting classes: {list(self.classes_of_interest.values())}")
            
        except ImportError:
            logger.error("ultralytics package not installed. Run: pip install ultralytics")
            self.model = None
        except Exception as e:
            logger.error(f"Error loading YOLO model: {e}")
            self.model = None
    
    def detect(self, frame: np.ndarray, frame_id: str = "") -> YOLODetectionResult:
        """
        Detect objects in a frame.
        
        Args:
            frame: Input frame as numpy array (BGR format from OpenCV)
            frame_id: Frame identifier
            
        Returns:
            YOLODetectionResult with detections
        """
        if self.model is None:
            logger.warning("YOLO model not loaded, returning empty result")
            return YOLODetectionResult(
                frame_id=frame_id,
                detections=[],
                objects=[],
                object_counts={}
            )
        
        try:
            # Run inference
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                verbose=False
            )
            
            detections = []
            objects = []
            object_counts = {}
            
            # Process results
            for result in results:
                boxes = result.boxes
                
                if boxes is None:
                    continue
                
                for box in boxes:
                    class_id = int(box.cls[0])
                    
                    # Skip if not a class of interest
                    if class_id not in self.classes_of_interest:
                        continue
                    
                    confidence = float(box.conf[0])
                    class_name = self.classes_of_interest[class_id]
                    
                    # Get bounding box coordinates
                    xyxy = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                    
                    detection = Detection(
                        class_name=class_name,
                        confidence=confidence,
                        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
                    )
                    detections.append(detection)
                    
                    # Track objects and counts
                    if class_name not in objects:
                        objects.append(class_name)
                    object_counts[class_name] = object_counts.get(class_name, 0) + 1
            
            result = YOLODetectionResult(
                frame_id=frame_id,
                detections=detections,
                objects=objects,
                object_counts=object_counts
            )
            
            if detections:
                logger.debug(f"Frame {frame_id}: detected {object_counts}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error during detection: {e}")
            return YOLODetectionResult(
                frame_id=frame_id,
                detections=[],
                objects=[],
                object_counts={}
            )
    
    def has_detections(self, frame: np.ndarray) -> bool:
        """
        Quick check if frame has any objects of interest.
        
        Args:
            frame: Input frame
            
        Returns:
            True if objects detected
        """
        result = self.detect(frame)
        return len(result.detections) > 0
    
    def get_vehicle_detections(self, result: YOLODetectionResult) -> List[Detection]:
        """
        Filter for vehicle detections only.
        
        Args:
            result: YOLO detection result
            
        Returns:
            List of vehicle detections
        """
        vehicle_types = {'car', 'truck', 'bus', 'motorcycle', 'bicycle'}
        return [d for d in result.detections if d.class_name in vehicle_types]
    
    def get_person_detections(self, result: YOLODetectionResult) -> List[Detection]:
        """
        Filter for person detections only.
        
        Args:
            result: YOLO detection result
            
        Returns:
            List of person detections
        """
        return [d for d in result.detections if d.class_name == 'person']
    
    def crop_detection(
        self,
        frame: np.ndarray,
        detection: Detection,
        padding: int = 10
    ) -> np.ndarray:
        """
        Crop a detected object from the frame.
        
        Args:
            frame: Full frame
            detection: Detection with bounding box
            padding: Extra padding around the crop
            
        Returns:
            Cropped image as numpy array
        """
        h, w = frame.shape[:2]
        
        x1 = max(0, detection.bbox.x1 - padding)
        y1 = max(0, detection.bbox.y1 - padding)
        x2 = min(w, detection.bbox.x2 + padding)
        y2 = min(h, detection.bbox.y2 + padding)
        
        return frame[y1:y2, x1:x2]
    
    def get_detection_center(self, detection: Detection) -> Tuple[int, int]:
        """
        Get center point of a detection.
        
        Args:
            detection: Detection object
            
        Returns:
            Tuple of (center_x, center_y)
        """
        cx = (detection.bbox.x1 + detection.bbox.x2) // 2
        cy = (detection.bbox.y1 + detection.bbox.y2) // 2
        return (cx, cy)
    
    def get_detection_area(self, detection: Detection) -> int:
        """
        Get area of detection bounding box.
        
        Args:
            detection: Detection object
            
        Returns:
            Area in pixels
        """
        width = detection.bbox.x2 - detection.bbox.x1
        height = detection.bbox.y2 - detection.bbox.y1
        return width * height
    
    def filter_by_size(
        self,
        detections: List[Detection],
        min_area: int = 1000,
        max_area: Optional[int] = None
    ) -> List[Detection]:
        """
        Filter detections by bounding box size.
        
        Args:
            detections: List of detections
            min_area: Minimum area in pixels
            max_area: Maximum area in pixels (optional)
            
        Returns:
            Filtered detections
        """
        filtered = []
        for det in detections:
            area = self.get_detection_area(det)
            if area >= min_area:
                if max_area is None or area <= max_area:
                    filtered.append(det)
        return filtered
    
    def format_detections_for_storage(
        self,
        result: YOLODetectionResult
    ) -> List[Dict[str, Any]]:
        """
        Format detections for database storage.
        
        Args:
            result: YOLO detection result
            
        Returns:
            List of detection dictionaries
        """
        return [
            {
                "class_name": d.class_name,
                "confidence": d.confidence,
                "bbox": {
                    "x1": d.bbox.x1,
                    "y1": d.bbox.y1,
                    "x2": d.bbox.x2,
                    "y2": d.bbox.y2
                }
            }
            for d in result.detections
        ]


class SimulatedObjectFilter:
    """
    Simulated object detector for testing without YOLO.
    Returns pre-defined detections based on frame timing.
    """
    
    # Simulated detection scenarios (matching video scenarios)
    SCENARIOS = {
        0: [{"class": "person", "bbox": [100, 100, 200, 300]}],
        30: [{"class": "truck", "bbox": [200, 150, 500, 400]}],
        60: [{"class": "person", "bbox": [150, 100, 250, 350]}],
        90: [{"class": "person", "bbox": [150, 100, 250, 350]}],
        120: [{"class": "person", "bbox": [150, 100, 250, 350]}],
        150: [{"class": "car", "bbox": [200, 200, 450, 380]}],
        180: [
            {"class": "person", "bbox": [100, 100, 200, 300]},
            {"class": "car", "bbox": [250, 200, 500, 380]}
        ],
        200: [{"class": "truck", "bbox": [180, 140, 480, 400]}],
        240: [{"class": "person", "bbox": [300, 150, 400, 350]}],
        300: [{"class": "motorcycle", "bbox": [200, 200, 350, 350]}],
        360: [{"class": "truck", "bbox": [200, 150, 500, 400]}],
    }
    
    def __init__(self, confidence: float = 0.85):
        """Initialize simulated detector."""
        self.confidence = confidence
        logger.info("Using simulated object detector")
    
    def detect(self, frame: np.ndarray, frame_id: str = "") -> YOLODetectionResult:
        """
        Return simulated detections based on frame timing.
        
        Args:
            frame: Input frame (used to extract frame number from frame_id)
            frame_id: Frame identifier
            
        Returns:
            Simulated YOLODetectionResult
        """
        # Extract frame number from frame_id or use 0
        try:
            if "_frame_" in frame_id:
                frame_num = int(frame_id.split("_frame_")[1])
            else:
                frame_num = 0
        except (ValueError, IndexError):
            frame_num = 0
        
        # Use frame_num directly - SCENARIOS keys are frame numbers (0, 30, 60...)
        # that correspond to video time at 30 FPS
        scenario_key = frame_num
        
        # Find applicable scenario
        applicable_detections = []
        for scenario_time, dets in sorted(self.SCENARIOS.items()):
            if scenario_time <= scenario_key:
                applicable_detections = dets
            else:
                break
        
        # Convert to Detection objects
        detections = []
        objects = []
        object_counts = {}
        
        for det in applicable_detections:
            class_name = det["class"]
            bbox = det["bbox"]
            
            detection = Detection(
                class_name=class_name,
                confidence=self.confidence,
                bbox=BoundingBox(x1=bbox[0], y1=bbox[1], x2=bbox[2], y2=bbox[3])
            )
            detections.append(detection)
            
            if class_name not in objects:
                objects.append(class_name)
            object_counts[class_name] = object_counts.get(class_name, 0) + 1
        
        return YOLODetectionResult(
            frame_id=frame_id,
            detections=detections,
            objects=objects,
            object_counts=object_counts
        )
    
    def has_detections(self, frame: np.ndarray) -> bool:
        """Check if frame would have detections."""
        return True  # Simulated always has detections
    
    def get_vehicle_detections(self, result: YOLODetectionResult) -> List[Detection]:
        """Filter for vehicle detections."""
        vehicle_types = {'car', 'truck', 'bus', 'motorcycle', 'bicycle'}
        return [d for d in result.detections if d.class_name in vehicle_types]
    
    def get_person_detections(self, result: YOLODetectionResult) -> List[Detection]:
        """Filter for person detections."""
        return [d for d in result.detections if d.class_name == 'person']
    
    def crop_detection(
        self,
        frame: np.ndarray,
        detection: Detection,
        padding: int = 10
    ) -> np.ndarray:
        """Crop detection from frame."""
        h, w = frame.shape[:2]
        x1 = max(0, detection.bbox.x1 - padding)
        y1 = max(0, detection.bbox.y1 - padding)
        x2 = min(w, detection.bbox.x2 + padding)
        y2 = min(h, detection.bbox.y2 + padding)
        return frame[y1:y2, x1:x2]


def create_object_filter(
    use_simulation: bool = False,
    model_name: str = "yolov8n.pt",
    confidence_threshold: float = None
) -> ObjectFilter | SimulatedObjectFilter:
    """
    Factory function to create object filter.
    
    Args:
        use_simulation: Force use of simulation
        model_name: YOLO model to use
        confidence_threshold: Detection confidence threshold
        
    Returns:
        ObjectFilter or SimulatedObjectFilter instance
    """
    if use_simulation:
        return SimulatedObjectFilter()
    
    try:
        return ObjectFilter(
            model_name=model_name,
            confidence_threshold=confidence_threshold
        )
    except Exception as e:
        logger.warning(f"Failed to load YOLO, using simulation: {e}")
        return SimulatedObjectFilter()
