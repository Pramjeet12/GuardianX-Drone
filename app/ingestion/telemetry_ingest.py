"""
Telemetry ingestion module.
Handles loading and processing drone telemetry data.
"""

import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Dict, Any, Tuple
import json
import logging

from app.schemas import TelemetryRecord, TelemetryData
from app.config import get_zone_from_coordinates

logger = logging.getLogger(__name__)


class TelemetryIngestor:
    """Handles telemetry data loading and processing."""
    
    def __init__(
        self,
        telemetry_path: str,
        metadata_path: Optional[str] = None,
        drone_id: str = "drone_01"
    ):
        """
        Initialize telemetry ingestor.
        
        Args:
            telemetry_path: Path to telemetry CSV file
            metadata_path: Optional path to metadata JSON file
            drone_id: Drone identifier
        """
        self.telemetry_path = Path(telemetry_path)
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self.drone_id = drone_id
        self.df: Optional[pd.DataFrame] = None
        self.metadata: Dict[str, Any] = {}
        self._start_time: Optional[datetime] = None
        
        # Load data
        self._load_metadata()
        self._load_telemetry()
    
    def _load_metadata(self):
        """Load metadata from JSON file."""
        if self.metadata_path and self.metadata_path.exists():
            try:
                with open(self.metadata_path, 'r') as f:
                    self.metadata = json.load(f)
                
                # Parse start time
                start_str = self.metadata.get("start_time")
                if start_str:
                    self._start_time = datetime.fromisoformat(start_str.replace('Z', '+00:00'))
                
                # Get drone ID from metadata if available
                self.drone_id = self.metadata.get("drone_id", self.drone_id)
                
                logger.info(f"Loaded metadata for drone {self.drone_id}")
            except Exception as e:
                logger.warning(f"Could not load metadata: {e}")
    
    def _load_telemetry(self):
        """Load telemetry data from CSV file."""
        if not self.telemetry_path.exists():
            logger.warning(f"Telemetry file not found: {self.telemetry_path}")
            self._create_empty_df()
            return
        
        try:
            self.df = pd.read_csv(self.telemetry_path)
            
            # Validate required columns
            required_cols = ['timestamp', 'latitude', 'longitude', 'altitude']
            missing = [col for col in required_cols if col not in self.df.columns]
            if missing:
                logger.error(f"Missing required columns: {missing}")
                self._create_empty_df()
                return
            
            # Parse timestamps
            self._parse_timestamps()
            
            # Add zone information
            self._add_zones()
            
            logger.info(f"Loaded {len(self.df)} telemetry records")
            
        except Exception as e:
            logger.error(f"Error loading telemetry: {e}")
            self._create_empty_df()
    
    def _create_empty_df(self):
        """Create empty DataFrame with correct schema."""
        self.df = pd.DataFrame(columns=[
            'timestamp', 'datetime', 'latitude', 'longitude', 'altitude', 'zone'
        ])
    
    def _parse_timestamps(self):
        """Parse and convert timestamps to datetime objects."""
        if self._start_time is None:
            self._start_time = datetime.now(timezone.utc)
        
        def parse_time(ts):
            """Parse timestamp string to datetime."""
            if isinstance(ts, datetime):
                return ts
            
            # Handle HH:MM:SS format
            if isinstance(ts, str) and ':' in ts:
                parts = ts.split(':')
                if len(parts) >= 2:
                    hours = int(parts[0])
                    minutes = int(parts[1])
                    seconds = int(parts[2]) if len(parts) > 2 else 0
                    
                    return self._start_time + timedelta(
                        hours=hours,
                        minutes=minutes,
                        seconds=seconds
                    )
            
            # Try parsing as ISO format
            try:
                return datetime.fromisoformat(str(ts).replace('Z', '+00:00'))
            except ValueError:
                pass
            
            # Fallback: treat as seconds offset
            try:
                return self._start_time + timedelta(seconds=float(ts))
            except (ValueError, TypeError):
                return self._start_time
        
        self.df['datetime'] = self.df['timestamp'].apply(parse_time)
        self.df = self.df.sort_values('datetime').reset_index(drop=True)
    
    def _add_zones(self):
        """Add zone information based on coordinates."""
        self.df['zone'] = self.df.apply(
            lambda row: get_zone_from_coordinates(row['latitude'], row['longitude']),
            axis=1
        )
    
    @property
    def start_time(self) -> datetime:
        """Get telemetry start time."""
        if self._start_time:
            return self._start_time
        if self.df is not None and len(self.df) > 0:
            return self.df['datetime'].iloc[0]
        return datetime.now(timezone.utc)
    
    @property
    def end_time(self) -> datetime:
        """Get telemetry end time."""
        if self.df is not None and len(self.df) > 0:
            return self.df['datetime'].iloc[-1]
        return self.start_time
    
    def get_nearest_telemetry(self, timestamp: datetime) -> Optional[TelemetryRecord]:
        """
        Get the telemetry record nearest to a given timestamp.
        
        Args:
            timestamp: Target timestamp
            
        Returns:
            Nearest TelemetryRecord or None
        """
        if self.df is None or len(self.df) == 0:
            return None
        
        # Calculate time differences
        time_diffs = (self.df['datetime'] - timestamp).abs()
        nearest_idx = time_diffs.idxmin()
        row = self.df.loc[nearest_idx]
        
        return TelemetryRecord(
            timestamp=row['datetime'],
            latitude=float(row['latitude']),
            longitude=float(row['longitude']),
            altitude=float(row['altitude']),
            drone_id=self.drone_id
        )
    
    def get_telemetry_at_time(self, timestamp: datetime) -> Tuple[float, float, float, str]:
        """
        Get telemetry values at a specific time.
        
        Args:
            timestamp: Target timestamp
            
        Returns:
            Tuple of (latitude, longitude, altitude, zone)
        """
        record = self.get_nearest_telemetry(timestamp)
        if record:
            zone = get_zone_from_coordinates(record.latitude, record.longitude)
            return (record.latitude, record.longitude, record.altitude, zone)
        
        # Return default values
        return (0.0, 0.0, 0.0, "unknown")
    
    def get_telemetry_range(
        self,
        start_time: datetime,
        end_time: datetime
    ) -> List[TelemetryRecord]:
        """
        Get all telemetry records within a time range.
        
        Args:
            start_time: Range start
            end_time: Range end
            
        Returns:
            List of TelemetryRecord objects
        """
        if self.df is None or len(self.df) == 0:
            return []
        
        mask = (self.df['datetime'] >= start_time) & (self.df['datetime'] <= end_time)
        filtered = self.df[mask]
        
        return [
            TelemetryRecord(
                timestamp=row['datetime'],
                latitude=float(row['latitude']),
                longitude=float(row['longitude']),
                altitude=float(row['altitude']),
                drone_id=self.drone_id
            )
            for _, row in filtered.iterrows()
        ]
    
    def get_all_records(self) -> List[TelemetryRecord]:
        """Get all telemetry records."""
        if self.df is None:
            return []
        
        return [
            TelemetryRecord(
                timestamp=row['datetime'],
                latitude=float(row['latitude']),
                longitude=float(row['longitude']),
                altitude=float(row['altitude']),
                drone_id=self.drone_id
            )
            for _, row in self.df.iterrows()
        ]
    
    def get_telemetry_data(self) -> TelemetryData:
        """Get all telemetry as TelemetryData object."""
        return TelemetryData(
            drone_id=self.drone_id,
            records=self.get_all_records(),
            start_time=self.start_time,
            end_time=self.end_time
        )
    
    def get_zones_visited(self) -> List[str]:
        """Get list of unique zones in telemetry data."""
        if self.df is None or 'zone' not in self.df.columns:
            return []
        return self.df['zone'].unique().tolist()
    
    def is_stationary(
        self,
        timestamp: datetime,
        window_seconds: float = 5.0,
        threshold: float = 0.0001
    ) -> bool:
        """
        Check if drone is stationary at a given time.
        
        Args:
            timestamp: Time to check
            window_seconds: Time window to check for movement
            threshold: Coordinate change threshold
            
        Returns:
            True if drone is stationary
        """
        if self.df is None or len(self.df) < 2:
            return True
        
        start = timestamp - timedelta(seconds=window_seconds)
        end = timestamp + timedelta(seconds=window_seconds)
        
        records = self.get_telemetry_range(start, end)
        
        if len(records) < 2:
            return True
        
        # Check for movement
        lats = [r.latitude for r in records]
        lons = [r.longitude for r in records]
        
        lat_range = max(lats) - min(lats)
        lon_range = max(lons) - min(lons)
        
        return lat_range < threshold and lon_range < threshold
    
    def get_summary(self) -> Dict[str, Any]:
        """Get telemetry summary statistics."""
        if self.df is None or len(self.df) == 0:
            return {"error": "No telemetry data"}
        
        return {
            "drone_id": self.drone_id,
            "record_count": len(self.df),
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "duration_seconds": (self.end_time - self.start_time).total_seconds(),
            "zones_visited": self.get_zones_visited(),
            "altitude_range": {
                "min": float(self.df['altitude'].min()),
                "max": float(self.df['altitude'].max()),
                "mean": float(self.df['altitude'].mean())
            },
            "coordinate_bounds": {
                "lat_min": float(self.df['latitude'].min()),
                "lat_max": float(self.df['latitude'].max()),
                "lon_min": float(self.df['longitude'].min()),
                "lon_max": float(self.df['longitude'].max())
            }
        }


class SimulatedTelemetryIngestor:
    """
    Simulated telemetry ingestor for testing.
    Generates synthetic telemetry data matching simulated video scenarios.
    """
    
    # Zone coordinates and timeline
    ZONE_SEQUENCE = [
        {"start": 0, "zone": "main_gate", "lat": 12.9716, "lon": 77.5946, "alt": 120},
        {"start": 120, "zone": "garage", "lat": 12.9720, "lon": 77.5950, "alt": 115},
        {"start": 180, "zone": "parking_lot", "lat": 12.9718, "lon": 77.5948, "alt": 118},
        {"start": 240, "zone": "restricted_zone_a", "lat": 12.9722, "lon": 77.5952, "alt": 110},
        {"start": 300, "zone": "main_gate", "lat": 12.9716, "lon": 77.5946, "alt": 120},
    ]
    
    def __init__(self, drone_id: str = "drone_01", start_time: Optional[datetime] = None):
        """
        Initialize simulated telemetry ingestor.
        
        Args:
            drone_id: Drone identifier
            start_time: Start time for simulation
        """
        self.drone_id = drone_id
        self._start_time = start_time or datetime.now(timezone.utc)
        
        logger.info(f"Initialized simulated telemetry for {drone_id}")
    
    @property
    def start_time(self) -> datetime:
        return self._start_time
    
    def _get_position_at_time(self, seconds: float) -> Dict[str, float]:
        """Get interpolated position at a given time."""
        current_zone = self.ZONE_SEQUENCE[0]
        
        for zone in self.ZONE_SEQUENCE:
            if zone["start"] <= seconds:
                current_zone = zone
            else:
                break
        
        return {
            "latitude": current_zone["lat"],
            "longitude": current_zone["lon"],
            "altitude": current_zone["alt"],
            "zone": current_zone["zone"]
        }
    
    def get_nearest_telemetry(self, timestamp: datetime) -> TelemetryRecord:
        """Get telemetry at nearest point to timestamp."""
        seconds = (timestamp - self._start_time).total_seconds()
        pos = self._get_position_at_time(seconds)
        
        return TelemetryRecord(
            timestamp=timestamp,
            latitude=pos["latitude"],
            longitude=pos["longitude"],
            altitude=pos["altitude"],
            drone_id=self.drone_id
        )
    
    def get_telemetry_at_time(self, timestamp: datetime) -> Tuple[float, float, float, str]:
        """Get telemetry values at a specific time."""
        seconds = (timestamp - self._start_time).total_seconds()
        pos = self._get_position_at_time(seconds)
        
        return (pos["latitude"], pos["longitude"], pos["altitude"], pos["zone"])
    
    def is_stationary(self, timestamp: datetime, **kwargs) -> bool:
        """Simulated drones are always considered stationary for testing."""
        return True
    
    def get_summary(self) -> Dict[str, Any]:
        """Get telemetry summary."""
        return {
            "drone_id": self.drone_id,
            "is_simulated": True,
            "start_time": self._start_time.isoformat(),
            "zones": [z["zone"] for z in self.ZONE_SEQUENCE]
        }


def create_telemetry_ingestor(
    telemetry_path: Optional[str] = None,
    metadata_path: Optional[str] = None,
    use_simulation: bool = False,
    drone_id: str = "drone_01"
) -> TelemetryIngestor | SimulatedTelemetryIngestor:
    """
    Factory function to create appropriate telemetry ingestor.
    
    Args:
        telemetry_path: Path to telemetry CSV
        metadata_path: Path to metadata JSON
        use_simulation: Force use of simulation
        drone_id: Drone identifier
        
    Returns:
        TelemetryIngestor or SimulatedTelemetryIngestor instance
    """
    if use_simulation or not telemetry_path or not Path(telemetry_path).exists():
        logger.info("Using simulated telemetry ingestor")
        return SimulatedTelemetryIngestor(drone_id=drone_id)
    
    return TelemetryIngestor(
        telemetry_path=telemetry_path,
        metadata_path=metadata_path,
        drone_id=drone_id
    )
