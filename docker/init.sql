-- Initialize database schema for drone security agent

-- Frames table: stores frame metadata and analysis results
CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT PRIMARY KEY,
    drone_id TEXT NOT NULL,
    timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    caption TEXT,
    objects JSONB DEFAULT '[]',
    object_counts JSONB DEFAULT '{}',
    detections JSONB DEFAULT '[]',
    location TEXT,
    zone TEXT,
    image_path TEXT,
    latitude DOUBLE PRECISION,
    longitude DOUBLE PRECISION,
    altitude DOUBLE PRECISION,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Telemetry table: stores drone telemetry data
CREATE TABLE IF NOT EXISTS telemetry (
    id SERIAL PRIMARY KEY,
    drone_id TEXT NOT NULL,
    timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    latitude DOUBLE PRECISION NOT NULL,
    longitude DOUBLE PRECISION NOT NULL,
    altitude DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Events table: stores detected security events
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    drone_id TEXT NOT NULL,
    timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    zone TEXT,
    description TEXT,
    severity TEXT DEFAULT 'low',
    event_metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Alerts table: stores generated alerts
CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    alert_type TEXT NOT NULL,
    drone_id TEXT NOT NULL,
    timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    zone TEXT,
    description TEXT NOT NULL,
    severity TEXT DEFAULT 'medium',
    related_frames JSONB DEFAULT '[]',
    acknowledged BOOLEAN DEFAULT FALSE,
    acknowledged_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Vehicle appearances: tracks vehicle sightings for repeat detection
CREATE TABLE IF NOT EXISTS vehicle_appearances (
    id SERIAL PRIMARY KEY,
    drone_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    zone TEXT,
    vehicle_type TEXT,
    embedding_id TEXT,
    image_path TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for efficient querying
CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames(timestamp);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);
CREATE INDEX IF NOT EXISTS idx_frames_drone_id ON frames(drone_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp ON telemetry(timestamp);
CREATE INDEX IF NOT EXISTS idx_telemetry_drone_id ON telemetry(drone_id);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_type ON alerts(alert_type);
CREATE INDEX IF NOT EXISTS idx_vehicle_appearances_timestamp ON vehicle_appearances(timestamp);
