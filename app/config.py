"""
Configuration module for Drone Security Agent.
Loads environment variables and provides typed configuration.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional
import os
from pathlib import Path


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Database Configuration
    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="drone_security", alias="POSTGRES_DB")
    postgres_user: str = Field(default="drone_user", alias="POSTGRES_USER")
    postgres_password: str = Field(default="drone_password", alias="POSTGRES_PASSWORD")
    
    # ChromaDB Configuration
    chroma_host: str = Field(default="localhost", alias="CHROMA_HOST")
    chroma_port: int = Field(default=8000, alias="CHROMA_PORT")
    
    # OpenAI Configuration
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    
    # BLIP Server Configuration
    blip_server_url: str = Field(default="http://localhost:5000", alias="BLIP_SERVER_URL")
    
    # Application Paths
    data_dir: str = Field(default="./data", alias="DATA_DIR")
    frames_dir: str = Field(default="./data/frames", alias="FRAMES_DIR")
    
    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    
    # Processing Configuration
    frame_sample_rate: int = Field(default=1, alias="FRAME_SAMPLE_RATE")
    frame_skip_factor: int = Field(default=1, alias="FRAME_SKIP_FACTOR")  # Skip every N frames (2 = process every other frame)
    async_blip_batch_size: int = Field(default=2, alias="ASYNC_BLIP_BATCH_SIZE")  # Number of parallel BLIP requests
    yolo_confidence_threshold: float = Field(default=0.5, alias="YOLO_CONFIDENCE_THRESHOLD")
    clip_similarity_threshold: float = Field(default=0.85, alias="CLIP_SIMILARITY_THRESHOLD")
    
    # Alert Configuration
    loitering_threshold_minutes: int = Field(default=3, alias="LOITERING_THRESHOLD_MINUTES")
    night_start_hour: int = Field(default=0, alias="NIGHT_START_HOUR")
    night_end_hour: int = Field(default=5, alias="NIGHT_END_HOUR")
    
    @property
    def postgres_url(self) -> str:
        """Generate PostgreSQL connection URL."""
        return f"postgresql://{self.postgres_user}:{self.postgres_password}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
    
    @property
    def chroma_url(self) -> str:
        """Generate ChromaDB connection URL."""
        return f"http://{self.chroma_host}:{self.chroma_port}"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


# Zone Configuration
ZONE_MAP = {
    # (latitude, longitude): zone_name
    # Drone 01 zones - main property
    (12.9716, 77.5946): "main_gate",
    (12.9720, 77.5950): "garage",
    (12.9718, 77.5948): "parking_lot",
    (12.9714, 77.5944): "warehouse",
    (12.9722, 77.5952): "restricted_zone_a",
    # Drone 02 zones - parking garage B
    (37.7751, -122.4185): "parking_zone_b",
    (37.7752, -122.4186): "entry_ramp_b",
    (37.7753, -122.4187): "exit_ramp_b",
    (37.7754, -122.4188): "restricted_zone_b",
}

# Restricted zones for security alerts
RESTRICTED_ZONES = ["restricted_zone_a", "restricted_zone_b"]


# YOLO classes of interest
YOLO_CLASSES_OF_INTEREST = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Alert severity levels
SEVERITY_LEVELS = {
    "loitering": "medium",
    "repeated_vehicle": "low",
    "restricted_zone": "high",
    "night_activity": "medium",
}


def get_zone_from_coordinates(lat: float, lon: float, threshold: float = 0.0005) -> str:
    """
    Get zone name from GPS coordinates.
    
    Args:
        lat: Latitude
        lon: Longitude
        threshold: Distance threshold for matching
        
    Returns:
        Zone name or "unknown" if no match found
    """
    min_distance = float('inf')
    closest_zone = "unknown"
    
    for (zone_lat, zone_lon), zone_name in ZONE_MAP.items():
        distance = ((lat - zone_lat) ** 2 + (lon - zone_lon) ** 2) ** 0.5
        if distance < min_distance and distance < threshold:
            min_distance = distance
            closest_zone = zone_name
    
    return closest_zone


def is_restricted_zone(zone: str) -> bool:
    """Check if a zone is restricted."""
    return zone in RESTRICTED_ZONES


def is_night_time(timestamp_or_hour, night_start: int = 0, night_end: int = 5) -> bool:
    """
    Check if the given time falls within night hours.
    
    Args:
        timestamp_or_hour: datetime object or hour integer
        night_start: Night start hour (default 0)
        night_end: Night end hour (default 5)
        
    Returns:
        True if night time
    """
    from datetime import datetime
    
    if isinstance(timestamp_or_hour, datetime):
        hour = timestamp_or_hour.hour
    else:
        hour = int(timestamp_or_hour)
    
    return night_start <= hour < night_end


# Create global settings instance
settings = Settings()


# Ensure directories exist
def ensure_directories():
    """Create necessary directories if they don't exist."""
    Path(settings.data_dir).mkdir(parents=True, exist_ok=True)
    # Note: frames_dir is created per-drone in FrameSampler


ensure_directories()
