"""
Frame sampler module.
Handles sampling frames from video at specified rates.
"""

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Generator, Tuple, Optional, Dict, Any, List
import logging
import os

from app.config import settings

logger = logging.getLogger(__name__)


class FrameSampler:
    """Samples frames from video at configurable rates."""
    
    def __init__(
        self,
        sample_rate: int = 1,
        output_dir: Optional[str] = None
    ):
        """
        Initialize frame sampler.
        
        Args:
            sample_rate: Frames per second to sample (default: 1)
            output_dir: Directory to save sampled frames (optional)
        """
        self.sample_rate = sample_rate
        self.output_dir = Path(output_dir) if output_dir else Path(settings.frames_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Frame sampler initialized: {sample_rate} FPS, output: {self.output_dir}")
    
    def sample_from_capture(
        self,
        cap: cv2.VideoCapture,
        start_time: datetime,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        drone_id: str = "drone_01"
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Sample frames from OpenCV VideoCapture.
        
        Args:
            cap: OpenCV VideoCapture object
            start_time: Video start time
            start_frame: Starting frame number
            end_frame: Ending frame number (optional)
            drone_id: Drone identifier
            
        Yields:
            Dictionary with frame data
        """
        if not cap.isOpened():
            logger.error("Video capture is not opened")
            return
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_interval = int(fps / self.sample_rate) if self.sample_rate > 0 else 1
        
        end_frame = end_frame or total_frames
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        current_frame = start_frame
        
        logger.info(f"Sampling {end_frame - start_frame} frames at {self.sample_rate} FPS")
        
        while current_frame < end_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Get actual timestamp from video
            msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamp = start_time + timedelta(milliseconds=msec)
            
            # Generate frame ID
            frame_id = f"{drone_id}_frame_{current_frame:06d}"
            
            yield {
                "frame_id": frame_id,
                "frame_number": current_frame,
                "frame": frame,
                "timestamp": timestamp,
                "drone_id": drone_id,
                "width": frame.shape[1],
                "height": frame.shape[0]
            }
            
            current_frame += frame_interval
    
    def save_frame(
        self,
        frame: np.ndarray,
        frame_id: str,
        timestamp: datetime,
        drone_id: str = "drone_01"
    ) -> Optional[str]:
        """
        Save a frame to disk.
        
        Args:
            frame: Frame as numpy array
            frame_id: Unique frame identifier
            timestamp: Frame timestamp
            drone_id: Drone identifier
            
        Returns:
            Path to saved frame or None if failed
        """
        try:
            # Create date-based subdirectory
            date_str = timestamp.strftime("%Y-%m-%d")
            date_dir = self.output_dir / drone_id / date_str
            date_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate filename
            time_str = timestamp.strftime("%H%M%S")
            filename = f"{frame_id}_{time_str}.jpg"
            filepath = date_dir / filename
            
            # Save frame
            cv2.imwrite(str(filepath), frame)
            
            logger.debug(f"Saved frame to {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Error saving frame {frame_id}: {e}")
            return None
    
    def save_cropped_object(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        frame_id: str,
        object_type: str,
        object_index: int,
        timestamp: datetime,
        drone_id: str = "drone_01"
    ) -> Optional[str]:
        """
        Save a cropped object from a frame.
        
        Args:
            frame: Full frame as numpy array
            bbox: Bounding box (x1, y1, x2, y2)
            frame_id: Frame identifier
            object_type: Type of object
            object_index: Index of object in frame
            timestamp: Frame timestamp
            drone_id: Drone identifier
            
        Returns:
            Path to saved crop or None if failed
        """
        try:
            x1, y1, x2, y2 = bbox
            
            # Ensure valid bounding box
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w))
            x2 = max(0, min(x2, w))
            y1 = max(0, min(y1, h))
            y2 = max(0, min(y2, h))
            
            if x2 <= x1 or y2 <= y1:
                logger.warning(f"Invalid bounding box: {bbox}")
                return None
            
            # Crop the object
            cropped = frame[y1:y2, x1:x2]
            
            # Create directory
            date_str = timestamp.strftime("%Y-%m-%d")
            crops_dir = self.output_dir / drone_id / date_str / "crops"
            crops_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate filename
            filename = f"{frame_id}_{object_type}_{object_index}.jpg"
            filepath = crops_dir / filename
            
            # Save cropped image
            cv2.imwrite(str(filepath), cropped)
            
            logger.debug(f"Saved cropped {object_type} to {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Error saving cropped object: {e}")
            return None
    
    def get_frame_from_path(self, image_path: str) -> Optional[np.ndarray]:
        """
        Load a frame from disk.
        
        Args:
            image_path: Path to saved frame
            
        Returns:
            Frame as numpy array or None if failed
        """
        try:
            if not os.path.exists(image_path):
                logger.warning(f"Frame not found: {image_path}")
                return None
            
            frame = cv2.imread(image_path)
            return frame
            
        except Exception as e:
            logger.error(f"Error loading frame from {image_path}: {e}")
            return None
    
    def resize_frame(
        self,
        frame: np.ndarray,
        max_size: int = 640
    ) -> np.ndarray:
        """
        Resize frame while maintaining aspect ratio.
        
        Args:
            frame: Input frame
            max_size: Maximum dimension size
            
        Returns:
            Resized frame
        """
        h, w = frame.shape[:2]
        
        if max(h, w) <= max_size:
            return frame
        
        if w > h:
            new_w = max_size
            new_h = int(h * max_size / w)
        else:
            new_h = max_size
            new_w = int(w * max_size / h)
        
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    def frame_to_base64(self, frame: np.ndarray, quality: int = 85) -> str:
        """
        Convert frame to base64 string.
        
        Args:
            frame: Frame as numpy array
            quality: JPEG quality (1-100)
            
        Returns:
            Base64 encoded string
        """
        import base64
        
        # Encode as JPEG
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        _, buffer = cv2.imencode('.jpg', frame, encode_params)
        
        # Convert to base64
        base64_str = base64.b64encode(buffer).decode('utf-8')
        
        return base64_str
    
    def base64_to_frame(self, base64_str: str) -> Optional[np.ndarray]:
        """
        Convert base64 string to frame.
        
        Args:
            base64_str: Base64 encoded image
            
        Returns:
            Frame as numpy array or None if failed
        """
        import base64
        
        try:
            # Decode base64
            image_data = base64.b64decode(base64_str)
            
            # Convert to numpy array
            nparr = np.frombuffer(image_data, np.uint8)
            
            # Decode image
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error decoding base64 image: {e}")
            return None
    
    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """
        Draw detection boxes on frame.
        
        Args:
            frame: Input frame
            detections: List of detections with bbox and class info
            color: Box color (BGR)
            thickness: Line thickness
            
        Returns:
            Frame with drawn boxes
        """
        result = frame.copy()
        
        for det in detections:
            bbox = det.get("bbox", {})
            if isinstance(bbox, dict):
                x1, y1 = bbox.get("x1", 0), bbox.get("y1", 0)
                x2, y2 = bbox.get("x2", 0), bbox.get("y2", 0)
            else:
                x1, y1, x2, y2 = bbox
            
            class_name = det.get("class_name", "unknown")
            confidence = det.get("confidence", 0)
            
            # Draw rectangle
            cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            cv2.rectangle(
                result,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            
            cv2.putText(
                result,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1
            )
        
        return result
    
    def cleanup_old_frames(self, days_to_keep: int = 7):
        """
        Remove frames older than specified days.
        
        Args:
            days_to_keep: Number of days to retain frames
        """
        cutoff = datetime.now() - timedelta(days=days_to_keep)
        
        try:
            for drone_dir in self.output_dir.iterdir():
                if not drone_dir.is_dir():
                    continue
                
                for date_dir in drone_dir.iterdir():
                    if not date_dir.is_dir():
                        continue
                    
                    try:
                        dir_date = datetime.strptime(date_dir.name, "%Y-%m-%d")
                        if dir_date < cutoff:
                            import shutil
                            shutil.rmtree(date_dir)
                            logger.info(f"Removed old frames: {date_dir}")
                    except ValueError:
                        continue
                        
        except Exception as e:
            logger.error(f"Error cleaning up old frames: {e}")
