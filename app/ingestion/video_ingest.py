"""
Video ingestion module.
Handles loading and processing video files from drone footage.
"""

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Generator, Optional, Tuple, Dict, Any
import json
import logging

logger = logging.getLogger(__name__)


class VideoIngestor:
    """Handles video file loading and frame extraction."""
    
    def __init__(self, video_path: str, metadata_path: Optional[str] = None):
        """
        Initialize video ingestor.
        
        Args:
            video_path: Path to the video file
            metadata_path: Optional path to metadata JSON file
        """
        self.video_path = Path(video_path)
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self.cap: Optional[cv2.VideoCapture] = None
        self.metadata: Dict[str, Any] = {}
        
        # Load metadata if available
        if self.metadata_path and self.metadata_path.exists():
            self._load_metadata()
        
        # Initialize video capture
        self._init_video_capture()
    
    def _load_metadata(self):
        """Load metadata from JSON file."""
        try:
            with open(self.metadata_path, 'r') as f:
                self.metadata = json.load(f)
            logger.info(f"Loaded metadata: {self.metadata}")
        except Exception as e:
            logger.warning(f"Could not load metadata: {e}")
            self.metadata = {}
    
    def _init_video_capture(self):
        """Initialize OpenCV video capture."""
        if not self.video_path.exists():
            logger.warning(f"Video file not found: {self.video_path}")
            logger.info("Will use simulated frames instead")
            self.cap = None
            return
        
        self.cap = cv2.VideoCapture(str(self.video_path))
        
        if not self.cap.isOpened():
            logger.error(f"Could not open video: {self.video_path}")
            self.cap = None
            return
        
        # Get video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"Video loaded: {self.frame_count} frames, {self.fps} FPS, {self.width}x{self.height}")
    
    @property
    def drone_id(self) -> str:
        """Get drone ID from metadata or default."""
        return self.metadata.get("drone_id", "drone_01")
    
    @property
    def start_time(self) -> datetime:
        """Get video start time from metadata or use current time."""
        start_str = self.metadata.get("start_time")
        if start_str:
            try:
                return datetime.fromisoformat(start_str.replace('Z', '+00:00'))
            except ValueError:
                pass
        return datetime.now(timezone.utc)
    
    @property
    def video_fps(self) -> float:
        """Get video FPS from capture or metadata."""
        if self.cap:
            return self.fps
        return float(self.metadata.get("fps", 30))
    
    def get_frame_timestamp(self, frame_number: int) -> datetime:
        """
        Calculate timestamp for a frame number.
        
        Uses actual video timestamp if available, otherwise calculates from frame number.
        
        Args:
            frame_number: Frame number (0-indexed)
            
        Returns:
            Datetime timestamp for the frame
        """
        if self.cap:
            # Get actual timestamp from video
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            return self.start_time + timedelta(milliseconds=msec)
        else:
            # Calculate from frame number and FPS
            seconds = frame_number / self.video_fps
            return self.start_time + timedelta(seconds=seconds)
    
    def read_frame(self, frame_number: Optional[int] = None) -> Optional[Tuple[int, np.ndarray, datetime]]:
        """
        Read a single frame.
        
        Args:
            frame_number: Optional frame number to seek to. If None, reads next frame.
            
        Returns:
            Tuple of (frame_number, frame_array, timestamp) or None if no frame available
        """
        if not self.cap:
            return None
        
        if frame_number is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        
        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        ret, frame = self.cap.read()
        
        if not ret:
            return None
        
        # Get actual timestamp from video
        msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        timestamp = self.start_time + timedelta(milliseconds=msec)
        
        return (current_frame, frame, timestamp)
    
    def iterate_frames(
        self,
        sample_rate: int = 1,
        start_frame: int = 0,
        end_frame: Optional[int] = None
    ) -> Generator[Tuple[int, np.ndarray, datetime], None, None]:
        """
        Iterate through video frames at specified sample rate.
        
        Args:
            sample_rate: Frames per second to sample (1 = 1 FPS)
            start_frame: Starting frame number
            end_frame: Optional ending frame number
            
        Yields:
            Tuple of (frame_number, frame_array, timestamp)
        """
        if not self.cap:
            logger.warning("No video capture available")
            return
        
        # Calculate frame interval based on sample rate
        frame_interval = int(self.fps / sample_rate) if sample_rate > 0 else 1
        
        # Set starting position
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        current_frame = start_frame
        frames_to_process = end_frame or self.frame_count
        
        while current_frame < frames_to_process:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
            ret, frame = self.cap.read()
            
            if not ret:
                break
            
            # Get actual timestamp from video
            msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamp = self.start_time + timedelta(milliseconds=msec)
            
            yield (current_frame, frame, timestamp)
            
            current_frame += frame_interval
    
    def get_video_info(self) -> Dict[str, Any]:
        """Get video information."""
        return {
            "video_path": str(self.video_path),
            "drone_id": self.drone_id,
            "start_time": self.start_time.isoformat(),
            "fps": self.video_fps,
            "frame_count": self.frame_count if self.cap else 0,
            "width": self.width if self.cap else 0,
            "height": self.height if self.cap else 0,
            "duration_seconds": self.frame_count / self.fps if self.cap and self.fps > 0 else 0,
            "has_video": self.cap is not None
        }
    
    def close(self):
        """Release video capture resources."""
        if self.cap:
            self.cap.release()
            self.cap = None
            logger.info("Video capture released")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


class SimulatedVideoIngestor:
    """
    Simulated video ingestor for testing without actual video files.
    Generates synthetic frames with text descriptions.
    """
    
    # Simulated scenarios for testing
    SCENARIOS = [
        {"time": 0, "objects": ["person"], "description": "Person walking near main gate"},
        {"time": 30, "objects": ["truck"], "description": "Blue truck entering through main gate"},
        {"time": 60, "objects": ["person"], "description": "Person standing at main gate"},
        {"time": 90, "objects": ["person"], "description": "Person still at main gate"},
        {"time": 120, "objects": ["person"], "description": "Person loitering at main gate"},
        {"time": 150, "objects": ["car"], "description": "Red car parked at garage"},
        {"time": 180, "objects": ["person", "car"], "description": "Person near red car at garage"},
        {"time": 200, "objects": ["truck"], "description": "Blue truck at parking lot"},
        {"time": 240, "objects": ["person"], "description": "Person in restricted zone A"},
        {"time": 300, "objects": ["motorcycle"], "description": "Motorcycle at main gate"},
        {"time": 360, "objects": ["truck"], "description": "Blue truck leaving through main gate"},
    ]
    
    def __init__(self, drone_id: str = "drone_01", start_time: Optional[datetime] = None):
        """
        Initialize simulated video ingestor.
        
        Args:
            drone_id: Drone identifier
            start_time: Start time for simulation
        """
        self.drone_id = drone_id
        self._start_time = start_time or datetime.now(timezone.utc)
        self.current_frame = 0
        self.fps = 30
        
        logger.info(f"Initialized simulated video for {drone_id}")
    
    @property
    def start_time(self) -> datetime:
        return self._start_time
    
    @property
    def video_fps(self) -> float:
        return self.fps
    
    def get_scenario_for_time(self, seconds: int) -> Dict[str, Any]:
        """Get the scenario for a given time in seconds."""
        applicable = None
        for scenario in self.SCENARIOS:
            if scenario["time"] <= seconds:
                applicable = scenario
            else:
                break
        
        return applicable or {"time": seconds, "objects": [], "description": "Empty scene"}
    
    def generate_frame(self, frame_number: int) -> Tuple[int, np.ndarray, datetime, Dict[str, Any]]:
        """
        Generate a simulated frame.
        
        Args:
            frame_number: Frame number
            
        Returns:
            Tuple of (frame_number, blank_frame, timestamp, scenario_info)
        """
        # Calculate timestamp
        seconds = frame_number / self.fps
        timestamp = self.start_time + timedelta(seconds=seconds)
        
        # Get scenario for this time
        scenario = self.get_scenario_for_time(int(seconds))
        
        # Generate a blank frame (640x480 black image)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add text description to frame for visualization
        cv2.putText(
            frame,
            scenario["description"][:50],
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )
        cv2.putText(
            frame,
            f"Frame: {frame_number}, Time: {seconds:.1f}s",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1
        )
        
        return (frame_number, frame, timestamp, scenario)
    
    def iterate_frames(
        self,
        sample_rate: int = 1,
        duration_seconds: int = 400
    ) -> Generator[Tuple[int, np.ndarray, datetime, Dict[str, Any]], None, None]:
        """
        Iterate through simulated frames.
        
        Args:
            sample_rate: Frames per second to yield
            duration_seconds: Total duration in seconds
            
        Yields:
            Tuple of (frame_number, frame_array, timestamp, scenario_info)
        """
        frame_interval = int(self.fps / sample_rate)
        total_frames = duration_seconds * self.fps
        
        for frame_number in range(0, total_frames, frame_interval):
            yield self.generate_frame(frame_number)
    
    async def stream_frames(
        self,
        sample_rate: int = 1,
        duration_seconds: int = 400
    ):
        """
        Async generator for streaming simulated frames.
        
        Args:
            sample_rate: Frames per second to yield
            duration_seconds: Total duration in seconds
            
        Yields:
            Dictionary with frame data
        """
        import asyncio
        
        frame_interval = int(self.fps / sample_rate)
        total_frames = duration_seconds * self.fps
        
        for frame_number in range(0, total_frames, frame_interval):
            frame_data = self.generate_frame(frame_number)
            frame_num, frame_array, timestamp, scenario = frame_data
            
            yield {
                'frame': frame_array,
                'frame_idx': frame_num,
                'timestamp': timestamp,
                'scenario': scenario
            }
            
            # Small delay to simulate real-time streaming
            await asyncio.sleep(0.01)
    
    def get_video_info(self) -> Dict[str, Any]:
        """Get simulated video information."""
        return {
            "video_path": "simulated",
            "drone_id": self.drone_id,
            "start_time": self.start_time.isoformat(),
            "fps": self.fps,
            "frame_count": len(self.SCENARIOS) * self.fps,
            "width": 640,
            "height": 480,
            "is_simulated": True
        }


def create_video_ingestor(
    video_path: Optional[str] = None,
    metadata_path: Optional[str] = None,
    use_simulation: bool = False,
    drone_id: str = "drone_01"
) -> VideoIngestor | SimulatedVideoIngestor:
    """
    Factory function to create appropriate video ingestor.
    
    Args:
        video_path: Path to video file
        metadata_path: Path to metadata JSON
        use_simulation: Force use of simulation
        drone_id: Drone identifier for simulation
        
    Returns:
        VideoIngestor or SimulatedVideoIngestor instance
    """
    if use_simulation or not video_path or not Path(video_path).exists():
        logger.info("Using simulated video ingestor")
        return SimulatedVideoIngestor(drone_id=drone_id)
    
    return VideoIngestor(video_path=video_path, metadata_path=metadata_path)
