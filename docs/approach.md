# Approach Documentation

This document details the problem-solving journey behind the **Drone Security Analyst Agent**. It explains not just *what* was built, but *why* specific architectural choices were made

---

## 1. The Core Problem

Surveillance drones generate massive amounts of video data. The challenge was to build an AI system that doesn't just "see" pixels but "understands" security context in real-time.

### Key Challenges Identified

1. **Data Volume**: Processing 30 FPS video with heavy AI models is computationally expensive.
2. **Context Gap**: A simple object detector sees "A person." It does not know if that person has been there for 1 second or 1 hour (Loitering).

---

## 2. Evolution of the Solution

### Phase 1: The Naive Prototype

* **Approach**: Loop through every video frame -> Run Object Detection -> Print Alert.
* **Failure Point**: The system was incredibly slow (~0.8 FPS). It processed empty frames (walls, empty roads) with the same computational cost as critical events.

### Phase 2: Conditional Logic (YOLO -> BLIP)

* **Pivot**: Instead of blindly running heavy models,adopted a conditional flow: **If Object Detected -> Pass to BLIP**.
* **Reasoning**:
  * **Efficiency**: Running the heavy BLIP model on empty roads is wasteful.
  * **Gatekeeping**: We use the fast YOLO model as a gatekeeper. Only when YOLO confirms the presence of objects do we trigger the slower, more detailed BLIP captioning.

### Phase 3: Again optimized by using previous frame comparison

* **Thinking**: "Optimized the pipeline by using previous frame comparison"
* **Solution**:
  1. **Level 0**: Histogram Comparison. Is the frame identical to the last one? If yes, **STOP**. (Saves 99% compute).
  2. **Level 1**: YOLOv8. Are there objects? If no, **STOP**.
  3. **Level 2**: BLIP/CLIP. Describe the scene and identify specific vehicles.

---

## 3. Key Architectural Decisions

### 1. Separation of Telemetry and Video

* **Decision**: Treat Telemetry (GPS) and Video (MP4) as separate data streams joined by time.
* **Why**: Drones capture GPS at different rates (10Hz) than video (30Hz).
* **Implementation**: We built a **Time-Based Synchronizer** (`TelemetryIngestor`) that uses a "Nearest Neighbor" lookup. This allows us to map any video frame to a physical coordinate even if the timestamps don't perfectly align.

---

## 4. Addressing Specific Bottlenecks

| Bottleneck              | Insight                                                 | Solution                                                                                                                         |
| :---------------------- | :------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------- |
| **Latency**       | 90% of surveillance footage is static (nothing moving). | **Visual Similarity Skipping**: Calculate HSV histograms. If `diff < 5%`, skip all AI.                                   |
| **Memory Leaks**  | Python lists grow forever in indefinite loops.          | **Rolling Window**: Use `collections.deque(maxlen=1000)` for in-memory rules, relying on Postgres for long-term storage. |
| **Alert Fatigue** | A person standing still triggers 30 alerts per second.  | **Stateful Rule Engine**: The engine tracks `entry_time` and only fires `LOITERING` after `duration > threshold`.    |

---
