# GuardianX Drone: AI-Powered Surveillance & Security Intelligence System

> **"Intelligent Eyes in the Sky - Automated Threat Detection & Response"**

An intelligent AI-powered drone surveillance system that automatically detects security threats, generates real-time alerts, and answers natural language queries about monitored areas.

---

## Problem Statement

- Manual surveillance is expensive and prone to human error
- Security personnel cannot monitor 24/7 effectively
- Difficult to search through hours of footage for specific events
- Traditional systems generate too many false alarms

## GuardianX Drone Solution

- **Automated object detection** using YOLOv8 (real-time, accurate)
- **Intelligent rule-based alerts** (reduces false positives)
- **Natural language queries** - ask "Show all truck events today"
- **Dual-memory system** for context-aware threat assessment
- **Visual similarity matching** to track recurring threats

---

## Key Features

### 1. Real-Time Object Detection
- Uses **YOLOv8-Nano** model
- Detects: persons, cars, trucks, motorcycles, bicycles, buses
- Confidence threshold: 50%
- Processes video at 1 frame per second

### 2. Security Alert Rules (4 Types)

| Rule | Trigger Condition | Severity |
|------|-------------------|----------|
| **Loitering** | Person in zone ≥ 3 minutes | MEDIUM |
| **Repeated Vehicle** | Same vehicle appears 3+ times (CLIP >85%) | LOW |
| **Restricted Zone** | Any detection in forbidden area | HIGH |
| **Night Activity** | Any detection 00:00-05:00 | MEDIUM |

### 3. Natural Language Queries
- Ask questions like: *"Show all truck events today"*
- Powered by **GPT-3.5-turbo + LangChain**
- Generates video summaries on demand

### 4. Visual Similarity Matching
- Uses **CLIP** model to create image embeddings
- Identifies same vehicle/person appearing multiple times
- 85% similarity threshold for matching

---

## Technology Stack

| Category | Technology | Purpose |
|----------|------------|---------|
| **Object Detection** | YOLOv8-Nano (Ultralytics) | Detect persons, vehicles |
| **Image Captioning** | BLIP (Salesforce) | Generate scene descriptions |
| **Visual Similarity** | OpenCLIP (ViT-B-32) | 512-dim image embeddings |
| **Text Embeddings** | sentence-transformers | 384-dim semantic search |
| **LLM Agent** | GPT-3.5-turbo + LangChain | Natural language queries |
| **Video Processing** | OpenCV | Frame extraction |
| **Database** | PostgreSQL 15 | Frames, alerts, events |
| **Vector Database** | ChromaDB | Embedding search |
| **API Framework** | FastAPI + Uvicorn | BLIP server |
| **Containerization** | Docker Compose | Infrastructure |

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

## Project Structure

```
GuardianX Drone/
├── app/                          # Main application code
│   ├── main.py                   # Pipeline orchestrator
│   ├── server.py                 # Background server & query panel
│   ├── config.py                 # Settings and thresholds
│   ├── schemas.py                # Pydantic data models
│   ├── ingestion/                # Video & telemetry input
│   ├── preprocessing/            # Frame sampling & YOLO detection
│   ├── vlm_client/               # BLIP, CLIP, embeddings
│   ├── storage/                  # PostgreSQL & ChromaDB
│   ├── context/                  # Short-term & long-term memory
│   ├── rules/                    # Security rule implementations
│   └── agent/                    # LLM query handler
├── colab_vlm/                    # Google Colab BLIP notebook
├── data/                         # Sample drone data
├── docker/                       # PostgreSQL + ChromaDB setup
├── tests/                        # 26 pytest test cases
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## Quick Start

### Prerequisites
- Python 3.10+
- Docker & Docker Compose
- OpenAI API key
- Google Colab account (for BLIP)

### Step 1: Clone & Setup

```bash
git clone https://github.com/Pramjeet12/GuardianX-Drone.git
cd "GuardianX Drone"

python -m venv venv
.\venv\Scripts\activate    # Windows
# source venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

### Step 2: Configure Environment

```bash
cp .env.example .env
# Edit .env and add:
# OPENAI_API_KEY=sk-your-key-here
# BLIP_SERVER_URL=https://your-ngrok-url.ngrok-free.app
```

### Step 3: Start Databases

```bash
cd docker
docker-compose up -d
```

### Step 4: Run the Pipeline

```bash
# Simulated mode (for testing)
python -m app.main --simulated --max-frames 50

# With real video
python -m app.main --video data/drone_01/video.mp4

# Query mode
python -m app.server --query
```

---

## Sample Queries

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

## Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `FRAME_SAMPLE_RATE` | 1 | Frames per second to process |
| `LOITERING_THRESHOLD_MINUTES` | 3.0 | Time before loitering alert |
| `CLIP_SIMILARITY_THRESHOLD` | 0.85 | Vehicle re-ID threshold |
| `NIGHT_START_HOUR` | 0 | Night period start (24h) |
| `NIGHT_END_HOUR` | 5 | Night period end (24h) |
| `YOLO_CONFIDENCE_THRESHOLD` | 0.5 | Minimum detection confidence |

---

## Testing

```bash
python -m pytest tests/test_pipeline.py -v
# Expected: 26 passed
```

---

## Performance Optimizations

| Optimization | Benefit |
|--------------|---------|
| **Visual Skipping** | Skip 95% similar frames → 99% speedup on static scenes |
| **Smart Captioning** | Reuse captions for same objects → 80% API cost reduction |
| **Rolling Window** | `deque(maxlen=1000)` → Prevents memory overflow |
| **Embedding Deduplication** | 90% similarity threshold → No duplicate alerts |

---

## Future Roadmap

**Phase 1 - Enhanced Detection:**
- Face recognition for person re-identification
- Anomaly detection using autoencoders

**Phase 2 - Multi-Drone:**
- Multi-camera tracking across drone fleet
- Real-time streaming (RTSP/WebRTC)

**Phase 3 - Enterprise:**
- Mobile app for instant notifications
- Integration with physical security systems

---

## License

This project is for educational and demonstration purposes.

---

**Built with:** YOLOv8 • BLIP • CLIP • GPT-3.5 • PostgreSQL • ChromaDB • Docker
