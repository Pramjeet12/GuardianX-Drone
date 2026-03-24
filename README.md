# GuardianX Drone: AI-Powered Surveillance & Security Intelligence System

An intelligent AI-powered drone surveillance system that processes simulated drone telemetry and video frames to identify objects/events, generate real-time security alerts, and answer natural language queries about the monitored area.

---

## Feature Specification

### Value Proposition for Property Owners

> **"Enhances security with automated, intelligent monitoring"**

GuardianX Drone provides property owners with:

- **24/7 Automated Surveillance**: AI-powered object detection and tracking without manual monitoring
- **Real-time Security Alerts**: Instant notifications for loitering, unauthorized access, and suspicious activity
- **Searchable Video History**: Query past events using natural language (e.g., "show all truck events")
- **Intelligent Pattern Recognition**: Detects repeated visitors and unusual behavior patterns

### Key Requirements

1. **Automated Object Detection**: Identify persons, vehicles (cars, trucks, buses, motorcycles, bicycles) with 85%+ confidence
2. **Rule-Based Alert System**: Generate alerts for loitering (>3 min), restricted zone entry, night activity, and repeated vehicle appearances
3. **Frame-by-Frame Indexing**: Store and query frames by timestamp, zone, object type, or semantic similarity

---

### Performance Optimizations (v1.1)

We have implemented significant optimizations to ensure real-time performance and robustness:

| Feature                     | Before (Naive Approach)                                           | After (Optimized)                                                                                                                | Benefit                                                         |
| :-------------------------- | :---------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------- |
| **Visual Processing** | Processed*every* frame with YOLO + BLIP + CLIP (~1000ms/frame). | **Visual Skipping**: Calculates specific color histogram. If >95% similar to last frame, skips all AI inference.           | **99% Speedup** on static scenes (trees, empty gates).    |
| **Captioning**        | Called remote BLIP model for every detected object frame.         | **Smart Captioning**: If YOLO detects the same set of objects as the previous frame, we reuse the cached caption.          | **Reduces API/Model cost** by ~80% during ongoing events. |
| **Memory Management** | Stored alerts indefinitely in a growing list.                     | **Rolling Window**: Uses `deque(maxlen=1000)` to strictly limit memory usage.                                            | Prevents server crash on long-running deployments.              |
| **Data Integrity**    | Metadata (timestamps) ignored, defaulting to "now".               | **Strict Sync**: Enforces `metadata.json` loading, ensuring historical telemetry correlates perfectly with video frames. | Accurate forensic timeline analysis.                            |

---

## System Architecture

### High-Level Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                           INPUT SOURCES                                       │
├───────────────────┬────────────────────┬─────────────────────────────────────┤
│  🎥 Video Feed    │  📡 Telemetry CSV  │  🗺️ Zone Map                       │
│  (MP4 / Stream)   │  (GPS, Altitude)   │  (GPS → Zone Mapping)              │
└─────────┬─────────┴──────────┬─────────┴───────────────────────────────────┘
          │                     │
          ▼                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                        PROCESSING PIPELINE                                    │
├──────────────┬────────────────┬────────────────┬────────────────┬───────────┤
│ Frame Sample │ YOLOv8-Nano   │ BLIP (Colab)  │ CLIP          │ Sentence  │
│ (1 FPS)      │ Detection     │ Captioning    │ Embeddings    │ Transform │
│              │               │               │ (Vehicle ID)  │ (Text)    │
└──────┬───────┴───────┬───────┴───────┬───────┴───────┬───────┴─────┬─────┘
       │               │               │               │             │
       │               ▼               ▼               ▼             ▼
       │    ┌──────────────────────────────────────────────────────────────┐
       │    │                    STORAGE LAYER                              │
       │    ├────────────────────────┬─────────────────────────────────────┤
       │    │  🐘 PostgreSQL         │  🔮 ChromaDB (Vector DB)            │
       │    │  - Frames              │  - Text Embeddings (384-dim)        │
       │    │  - Alerts              │  - Image Embeddings (512-dim)       │
       │    │  - Events              │  - Semantic Search                  │
       │    │  - Vehicle Appearances │                                     │
       │    └────────────────────────┴─────────────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                       CONTEXT MANAGEMENT                                      │
├──────────────────────────────┬───────────────────────────────────────────────┤
│  🧠 Short-Term Memory        │  💾 Long-Term Memory                          │
│  (In-memory, 3 hours)        │  (PostgreSQL, 24 hours)                       │
│  - Zone presence tracking    │  - Vehicle appearance history                 │
│  - Active detections         │  - Event records                              │
└──────────────┬───────────────┴───────────────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                          RULE ENGINE                                          │
├─────────────────┬─────────────────┬─────────────────┬────────────────────────┤
│ 🚶 Loitering    │ 🚗 Repeated    │ 🚫 Restricted   │ 🌙 Night Activity     │
│ (≥3 min stay)   │ Vehicle        │ Zone Entry      │ (00:00-05:00)         │
│                 │ (CLIP >85%)    │                 │                       │
└─────────────────┴─────────────────┴─────────────────┴────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                          OUTPUT                                               │
├─────────────────┬─────────────────┬──────────────────────────────────────────┤
│ 🚨 Alerts       │ 📝 Event Logs   │ 💬 LLM Agent (GPT-3.5)                   │
│ (alerts.json)   │ (PostgreSQL)    │ (Natural Language Queries)               │
└─────────────────┴─────────────────┴──────────────────────────────────────────┘
```

### Data Flow Diagram

```mermaid
flowchart LR
    subgraph Input
        V[Video] --> FS[Frame Sampler]
        T[Telemetry] --> ZL[Zone Lookup]
    end
  
    subgraph Detection
        FS --> YOLO[YOLOv8-Nano]
        YOLO -->|Objects?| BLIP[BLIP Caption]
        YOLO -->|Vehicles| CLIP[CLIP Embed]
    end
  
    subgraph Storage
        BLIP --> PG[(PostgreSQL)]
        CLIP --> CH[(ChromaDB)]
    end
  
    subgraph Rules
        PG --> RE[Rule Engine]
        RE --> AL[Alerts]
    end
  
    subgraph Query
        AL --> LLM[GPT-3.5 Agent]
        LLM --> RESP[Response]
    end
```

---

## 🔧 Technology Stack & Design Decisions

### AI/ML Components

| Component                  | Technology                | Purpose                    | Why This Choice?                                                 |
| -------------------------- | ------------------------- | -------------------------- | ---------------------------------------------------------------- |
| **Object Detection** | YOLOv8-Nano               | Detect persons, vehicles   | Fastest YOLO variant, runs locally on CPU, 85%+ accuracy         |
| **Image Captioning** | BLIP (Salesforce)         | Describe scene context     | State-of-the-art VLM, runs on Colab GPU via ngrok                |
| **Vehicle Re-ID**    | CLIP (OpenAI)             | Visual similarity matching | 512-dim image embeddings enable comparing vehicles across frames |
| **Text Embeddings**  | sentence-transformers     | Semantic search            | all-MiniLM-L6-v2 is fast (384-dim) and accurate for captions     |
| **LLM Agent**        | GPT-3.5-turbo + LangChain | Query understanding        | Cost-effective, supports structured outputs                      |

### Why CLIP for Vehicle Re-Identification?

> CLIP generates 512-dimensional embeddings from cropped vehicle images. When the same vehicle reappears (even in different frames/zones), the cosine similarity between embeddings is >85%. This enables "repeated vehicle" detection without license plate recognition—useful for identifying suspicious patterns like "same blue truck visited 3 times today."

### Why BLIP for Captioning (not CLIP text)?

> BLIP is an image-to-text model that generates natural language descriptions: *"A blue sedan parked near the main gate."* CLIP only computes image-text similarity scores. We need actual captions for semantic search and LLM context.

> **Known Limitation (Unresolved):**
> **Spatial Ambiguity**: BLIP sometimes fluctuates between describing a "person near a car" versus "person and a car". We have strictly optimized the pipeline to reuse captions for static scenes (Smart Captioning), but this fundamental ambiguity in the model itself is **not fully solved**. However, for security alerting purposes (detecting presence), the current results are sufficient and robust using our logic layers.

---

## Project Structure

```


GuardianX Drone/
├── app/                          # Main application code
│   ├── main.py                   # Pipeline orchestrator (1074 lines)
│   ├── server.py                 # Background processing server & query panel
│   ├── config.py                 # Settings, zone maps, thresholds
│   ├── schemas.py                # Pydantic data models
│   │
│   ├── ingestion/                # Data input layer
│   │   ├── video_ingest.py       # OpenCV video loading + simulation
│   │   └── telemetry_ingest.py   # CSV parsing + GPS→Zone mapping
│   │
│   ├── preprocessing/            # Frame processing
│   │   ├── frame_sampler.py      # 1 FPS extraction, base64 encoding
│   │   └── object_filter.py      # YOLOv8-Nano detection
│   │
│   ├── vlm_client/               # Vision-Language Models
│   │   ├── blip_client.py        # BLIP server client (Colab/ngrok)
│   │   ├── clip_client.py        # OpenCLIP for vehicle embeddings
│   │   └── embedding_client.py   # sentence-transformers for text
│   │
│   ├── storage/                  # Persistence layer
│   │   ├── postgres.py           # SQLAlchemy ORM for frames/alerts
│   │   └── chroma.py             # ChromaDB vector collections
│   │
│   ├── context/                  # Memory management
│   │   ├── short_term.py         # In-memory 3-hour context
│   │   ├── long_term.py          # PostgreSQL-backed 24-hour history
│   │   └── context_builder.py    # Unified context for rules/LLM
│   │
│   ├── rules/                    # Security rule implementations
│   │   ├── rule_engine.py        # Orchestrator for all rules
│   │   ├── loitering.py          # Person in zone ≥3 minutes
│   │   ├── repeated_vehicle.py   # CLIP similarity >85%
│   │   ├── restricted_zone.py    # Entry to prohibited areas
│   │   └── night_activity.py     # Detection during 00:00-05:00
│   │
│   └── agent/                    # LLM integration
│       └── llm_agent.py          # LangChain + OpenAI query handler
│
├── colab_vlm/                    # Google Colab BLIP server
│   └── blip.ipynb                # FastAPI + ngrok for BLIP inference
│
├── data/                         # Sample data
│   ├── drone_01/                 # Main property drone
│   │   ├── metadata.json         # Drone config (fps, start_time)
│   │   └── telemetry.csv         # GPS coordinates by timestamp
│   │   └── video.mp4             # Video file
│   ├── drone_02/                 # Parking garage drone
│   │   ├── metadata.json
│   │   └── telemetry.csv
│   │   └── video.mp4             # Video file
│   ├── zone_map.json             # GPS → zone name mapping
│   └── alerts.json               # Generated alerts
│
├── docker/                       # Infrastructure
│   ├── docker-compose.yml        # PostgreSQL + ChromaDB
│   └── init.sql                  # Database schema
│
├── tests/                        # Test suite
│   └── test_pipeline.py          # 26 pytest test cases
│
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- Docker & Docker Compose
- OpenAI API key (for LLM queries)
- Google Colab account (for BLIP)

### 1. Clone and Setup

```bash
# Clone repository
git clone https://github.com/Pramjeet12/GuardianX-Drone.git
cd "GuardianX Drone"

python -m venv venv
.\venv\Scripts\activate 

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env

# Edit .env with your settings:
# OPENAI_API_KEY=sk-your-key-here
# BLIP_SERVER_URL=https://your-ngrok-url.ngrok-free.app
```

### 3. Start Infrastructure

```bash
cd docker
docker-compose up -d

# Verify services
docker-compose ps
# Expected: drone_security_postgres (5432), drone_security_chroma (8000)
```

### 4. Setup BLIP on Google Colab

1. Open [Google Colab](https://colab.research.google.com)
2. Create new notebook and paste contents from `colab_vlm/blip.ipynb`
3. Copy ngrok URL to your `.env` file

### 5. Run the Pipeline

```bash
# Simulated mode (for testing without video)
.\venv\Scripts\python.exe -m app.main --simulated --max-frames 50

# With real video file
.\venv\Scripts\python.exe -m app.main --video data/drone_01/video.mp4

# Interactive query mode
.\venv\Scripts\python.exe -m app.server --query
```

---

## Sample Output

### Console Logs

```
2026-01-22 10:15:30 - INFO - Processed frame 150: objects=['car'], zone=parking_lot
📝 BLIP Caption (Frame 150): Blue sedan parked near entrance
2026-01-22 10:15:31 - WARNING - 🚨 ALERT: restricted_zone - Unauthorized entry at restricted_zone_a
✅ Vehicle appearance saved: car in parking_lot
```

### Generated Alerts (alerts.json)

```json
{
  "alert_id": "alert_529a1102d599",
  "alert_type": "restricted_zone",
  "drone_id": "drone_01",
  "timestamp": "2026-01-22T10:15:30.016787Z",
  "zone": "restricted_zone_a",
  "description": "Unauthorized entry detected at restricted_zone_a. Objects: person.",
  "severity": "high",
  "related_frames": ["drone_01_frame_000043"]
}
```

### Query Examples

```
> "Show all truck events"
📊 Found 2 frames with trucks:
  - Frame 000030: Blue truck at main_gate (12:00)
  - Frame 000360: Same truck leaving via garage (12:45)

> "What alerts happened today?"
🚨 3 alerts generated:
  - RESTRICTED_ZONE: Person at zone_a (10:15) [HIGH]
  - REPEATED_VEHICLE: Same car seen 3 times (11:30) [MEDIUM]
  - LOITERING: Person at gate for 5 min (14:22) [MEDIUM]
```

---

## Testing

### Run All Tests

```bash
.\venv\Scripts\python.exe -m pytest tests/test_pipeline.py -v
```

### Expected Output

```
26 passed, 2 warnings in 13.26s
```

### Test Coverage

| Category          | Tests | Description                                 |
| ----------------- | ----- | ------------------------------------------- |
| Config Utilities  | 4     | Zone map, night time detection, GPS lookup  |
| Pydantic Schemas  | 4     | Detection, ProcessedFrame, Alert, Telemetry |
| Loitering Rule    | 3     | Threshold, below threshold, cooldown        |
| Restricted Zone   | 2     | Alert generation, no alert in normal zone   |
| Night Activity    | 2     | Night detection, no alert during day        |
| Repeated Vehicle  | 1     | Rule initialization                         |
| Context Builder   | 1     | Initialization and memory integration       |
| Short-Term Memory | 2     | Presence tracking, zone context             |
| Rule Engine       | 2     | Orchestration, alert filtering              |
| LLM Agent         | 3     | Query parsing, response generation          |
| Frame Sampler     | 1     | Sampling and storage                        |
| Object Filter     | 1     | YOLO detection interface                    |

---

## ⚙️ Configuration

| Setting                         | Default | Description                   |
| ------------------------------- | ------- | ----------------------------- |
| `FRAME_SAMPLE_RATE`           | 1       | Frames per second to process  |
| `LOITERING_THRESHOLD_MINUTES` | 3.0     | Time before loitering alert   |
| `CLIP_SIMILARITY_THRESHOLD`   | 0.85    | Vehicle re-ID threshold (0-1) |
| `NIGHT_START_HOUR`            | 0       | Night period start (24h)      |
| `NIGHT_END_HOUR`              | 5       | Night period end (24h)        |
| `YOLO_CONFIDENCE_THRESHOLD`   | 0.5     | Minimum detection confidence  |

---

## Performance Optimizations

### Current Optimizations

1. **Selective BLIP Invocation**: Only frames with YOLO detections are sent to BLIP (saves ~70% of API calls)
2. **Frame Skipping**: Configurable `FRAME_SKIP_FACTOR` to reduce processing load

### 1. Embedding-Based Alert Deduplication

**Problem:** The original system generated duplicate alerts when the same object (car, person) appeared in consecutive frames. A single car passing through could trigger 10-15 identical "repeated vehicle" alerts.

**Solution:** Implemented embedding-based deduplication using CLIP cosine similarity:

```
Frame 1: Car detected → Generate embedding → Create alert → Cache embedding
Frame 2: Same car → Generate embedding → Compare with cache (92% similarity) → Skip alert
Frame 3: Different car → Generate embedding → Compare (45% similarity) → Create new alert
```

**Key Parameters:**

| Parameter                      | Value                   | Purpose                                 |
| ------------------------------ | ----------------------- | --------------------------------------- |
| `dedup_similarity_threshold` | 0.90 (90%)              | Similarity above this skips alert       |
| Cache key                      | `(object_type, zone)` | Separate caching per object type & zone |

**Implementation:** `app/rules/repeated_vehicle.py` - `_check_embedding_dedup()` method

---

### 2. Person Re-Identification

**Problem:** The system only tracked vehicles for re-identification. Persons were detected but not tracked across zones, missing potential security threats like "same person loitering in multiple areas."

**Solution:** Extended CLIP embedding logic to include persons:

```
Before: CLIP embeddings → [car, truck, bus, motorcycle]
After:  CLIP embeddings → [car, truck, bus, motorcycle, person]
```

**Alert Severity:**

| Object Type | Severity | Rationale                                   |
| ----------- | -------- | ------------------------------------------- |
| Vehicle     | LOW      | Normal for vehicles to visit multiple times |
| Person      | MEDIUM   | More concerning—requires investigation     |

**How It Works:**

1. Person detected in `main_gate` → CLIP embedding stored in ChromaDB
2. Same person detected in `parking_lot` → Similarity search finds match (>85%)
3. Alert generated: "Person re-identified across zones: main_gate → parking_lot"

**Implementation:** `app/main.py` - extended `clip_object_types` list, `app/rules/repeated_vehicle.py` - severity logic

---

### 3. Video Summary Generation

**Problem:** Security operators needed to manually review hours of footage or scroll through hundreds of events to understand what happened during a shift.

**Solution:** LLM-powered video summary generation using stored events:

```python
from app.agent.llm_agent import create_llm_agent
from datetime import datetime, timedelta, timezone

agent = create_llm_agent()
end_time = datetime.now(timezone.utc)
start_time = end_time - timedelta(hours=1)

summary = agent.generate_video_summary(
    drone_id="drone_01",
    start_time=start_time,
    end_time=end_time
)
```

**Summary Contents:**

1. **Executive Summary** - 2-3 sentence overview
2. **Key Incidents** - Most significant security events
3. **Zone Activity** - Summary per monitored zone
4. **Timeline Highlights** - Critical events in order
5. **Recommendations** - Suggested actions

**Data Sources:**

- `events` table → All security events (detections, movements)
- `alerts` table → Generated alerts filtered by drone_id

**Implementation:**

- `app/storage/postgres.py` - `get_events_for_summary()` method
- `app/agent/llm_agent.py` - `generate_video_summary()` method
