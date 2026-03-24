# Drone Security Analyst Agent: Comprehensive Project Report

## 1. System Setup & Running Instructions

This section details how to deploy the Drone Security Agent from scratch. The system is containerized for reliability, requiring minimal host configuration.

### Prerequisites

* **Operating System**: Windows / Linux / macOS
* **Python**: Version 3.9 or higher
* **Docker Desktop**: Required for the database (PostgreSQL) and vector store (ChromaDB)
* **API Keys**: An OpenAI API key is required for the LLM agent features.

### Step-by-Step Installation

1. **Clone the Repository**
   Start by getting the source code to your local machine:

   ```bash
   git clone https://github.com/vinu0404/Flytbase-assingment.git
   cd drone-security-agent
   ```
2. **Initialize the Environment**
   It is best practice to run Python projects in a virtual environment to avoid dependency conflicts:

   ```bash
   # Create the virtual environment
   python -m venv venv

   # Activate it (Window)
   .\venv\Scripts\activate
   # Activate it (Unix)
   source venv/bin/activate
   ```
3. **Install Dependencies**
   Install the implementation libraries:

   ```bash
   pip install -r requirements.txt
   ```
4. **Service Configuration**
   The system uses environment variables for configuration. Set these up by copying the example file:

   ```bash
   cp .env.example .env
   ```

   Open the `.env` file in your editor and paste your OpenAI API key:

   ```ini
   OPENAI_API_KEY=sk-your-key-here
   ```
5. **Launch Infrastructure**
   Start the backing services (PostgreSQL and ChromaDB) using Docker Compose. This ensures you have a production-ready database environment immediately:

   ```bash
   cd docker
   docker-compose up -d
   ```

### Running the Application

The agent supports three distinct modes of operation to verify different parts of the pipeline:

* **Simulation Mode (Best for Verification)**
  If you don't have a real drone video feed, use this mode. It generates synthetic telemetry and video events (like a person walking into a restricted zone) to verify the system works:

  ```bash
  python -m app.main --simulated --max-frames 50
  ```
* **Real Video Processing**
  To process actual footage, point the agent to a video file. The system will ingest frames at 1 FPS:

  ```bash
  python -m app.main --server --watch-dir data --workers 2
  ```
* **Interactive Analyst Mode**
  Once data is processed, you can chat with the agent to ask questions about the efficient security events:

  ```bash
  python -m app.server --query
  ```

  *Example Query*: "Show me all loitering alerts from the main gate."

---

## 2. Code Documentation, Design Decisions & Optimizations

This section explains the system's architecture, highlighting the  optimizations that allow it to run efficiently.

* **Telemetry Sync**: Video frames are synchronized with GPS data using a "Nearest Neighbor" time-match algorithm.
* **Persistence**: Every detection, alert, and tracking event is committed to the database immediately. The `QueryPanel` reads directly from the DB

### 3.1 Telemetry & Zone Logic

The code uses strict logic to map pixel data to physical locations:

* **Time Synchronization**: The `TelemetryIngestor` calculates the absolute time difference between a video frame and all GPS records, selecting the closest match (`min(abs(diff))`).
* **Zone Geofencing**: Defined in `app/config.py`, zones are treated as points with a 55-meter radius (0.0005 degrees). The system calculates the Euclidean distance from the drone to known centers ("Main Gate", "Warehouse") to tag every frame with a location.

### Optimization Strategy

Processing video with AI is computationally expensive. So implemented two specific layers of optimization to ensure the system runs in real-time.

#### 1. Visual Similarity Skipping

Security cameras often stare at empty walls for hours. Running heavy AI models (YOLO/BLIP) on these identical frames is wasteful.

* **Implementation**: Calculated a color histogram (HSV) for every frame.
* **Logic**: If Frame N is >95% similar to Frame N-1, we **skip the entire AI pipeline**. We simply copy the metadata from the previous frame.
* **Impact**: On static scenes, this reduces CPU usage by >99%.

#### 2. Smart Captioning (Context Reuse)

Generating descriptions with BLIP is the slowest part of the pipeline (~1 second/frame).

* **Logic**: If YOLO detects the *exact same objects* (e.g., "1 car, 0 persons") as the previous frame, we assume the context hasn't changed. We reuse the previous caption ("A blue car parked...") instead of calling the BLIP server again.
* **Impact**: Drastically reduces latency during periods where objects are present but stationary.

---

## 3. AI Tools Integration

The system uses a "Cascade" of AI models, using cheaper models to filter work for expensive ones.

### 1. YOLOv8

* **Role**: Fast Object Detection.
* **Usage**: Runs on every non-skipped frame. It answers "Is there anything here?"
* **Impact**: Acts as the gatekeeper. If YOLO says "Empty", the pipeline stops, saving compute resourcesfor BLIP.

### 2. BLIP

* **Role**: Image Captioning.
* **Usage**: Called only when YOLO finds objects. It converts the visual scene into natural language (e.g., "A person near the gate").
* **Impact**: Provides rich textual context that simple object labels ("person") cannot capture.

### 3. CLIP

* **Role**: Vehicle/Person Re-Identification.
* **Usage**: Generates a 512-dimensional vector "fingerprint" for every cropped vehicle/Person image.
* **Impact**: Allows the system to recognize the *same* vehicle/Person across different times and zones (`similarity > 85%`).

### 4. GPT-3.5

* **Role**: Natural Language Understanding.
* **Usage**: Answer User Questions.

---

## 4. Design Artifacts

These flowcharts illustrate the actual execution paths in the code.

### Main Processing Pipeline

This flow runs for every second of video, showing the "Cascade" of decisions.

![Main Pipeline 1](docs/mainpipeline1.png)
![Main Pipeline 2](docs/mainpipleine2.png)

### User Query Flow

How a user's question triggers database lookups.

![User Query Flow](docs/userquery.png)

### Rule Engine Logic

The specific flow for determining if an alert should be triggered.

![Rule Logic](docs/rule-logic.png)


---

## 6. Video Summary Generation Flow

The specific logic for generating AI video summaries.

![Video Summary Flow](docs/videosummary.png)

---

## 5. Testing Documentation

The system was validated using a comprehensive suite of automated tests covering 12 distinct components

### Critical Test Scenarios (from `tests/test_pipeline.py`)

#### 1. The "Loitering" Scenario

* **Objective**: Verify that a person standing still is only flagged after exactly 3 minutes.
* **Test Case**: `TestLoiteringRule.test_loitering_detection`
* **Procedure**: We injected synthetic frames showing a "person" object in the "parking_lot" zone for timestamps `T` to `T + 4 minutes`.
* **Result**: The system correctly ignored the person for the first 2.9 minutes and triggered a `LOITERING` alert at minute 3.0.

#### 2. The "Restricted Zone" Scenario

* **Objective**: Ensure immediate high-priority alerts for unauthorized access.
* **Test Case**: `TestRestrictedZoneRule.test_restricted_zone_alert`
* **Procedure**: A single frame was injected with coordinates mapping to `restricted_zone_a`.
* **Result**: The system bypassed the loitering timer and immediately generated a `HIGH` severity alert.

#### 3. The "Night Activity" Scenario

* **Objective**: Verify time-of-day logic.
* **Test Case**: `TestNightActivityRule.test_night_activity_detection`
* **Procedure**: We fed the system frames timestamped at **02:00 AM**.
* **Result**: The `NightActivityRule` activated, flagging the movement as suspicious solely based on the timestamp, validating the temporal logic.

#### 4. System Drift & Cooldown

* **Objective**: Prevent alert spam.
* **Test Case**: `TestLoiteringRule.test_loitering_cooldown`
* **Procedure**: After triggering an alert, we continued to feed "person" frames.
* **Result**: The system respected the 5-minute cooldown period, suppressing duplicate alerts to keep the operator console clean.

### Summary

The test suite (26 passing tests) confirms that the core logic—temporal filtering, spatial geofencing, and rule evaluation—is deterministic and reliable across all defined security scenarios.
