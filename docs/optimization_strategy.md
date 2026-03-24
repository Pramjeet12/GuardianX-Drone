# Pipeline Optimization & Logical Analysis

## 🚀 Performance Optimization Strategy

### 1. The Bottleneck: VLM Latency
The current pipeline runs **YOLO (Detection)** -> **BLIP (Captioning)** -> **CLIP (Embedding)** sequentially for every sampled frame.
*   **YOLO**: ~50ms (CPU) - Fast.
*   **CLIP**: ~100ms (CPU) - Moderate.
*   **BLIP**: ~500ms-1500ms (Network/Colab) - **MAJOR BOTTLENECK**.

### 2. Proposed Solution: Visual Similarity Skipping
Surveillance footage is mostly static. Processing every frame is redundant.

**Algorithm:**
1.  **Read Frame N**.
2.  Compute **Histogram** (HSV/Grayscale) or lightweight hash.
3.  Compare with **Frame N-1**.
4.  **If Similarity > 95%:**
    *   **SKIP** YOLO, BLIP, CLIP.
    *   Copy previous detections to current timestamp.
    *   **Time Cost:** < 5ms. **Savings:** > 99%.
5.  **If Similarity < 95% (Motion detected):**
    *   Run YOLO.
    *   **Smart BLIP Trigger:** Only run BLIP if YOLO detects *different* object classes or counts than the last active frame. (e.g., "Car" -> "Car + Person").
    *   **Otherwise:** Reuse previous caption.

### 3. Accuracy Preservation
*   **YOLO** is still run on motion frames, so safetyCritical detections (Person/Weapon) are never missed.
*   **BLIP** is only skipped if the semantic scene (objects) hasn't changed, preventing "hallucinations" on static frames.

---

## 🧠 Logical Flow & Robustness Improvements

### 1. Memory Leak Prevention
**Current State:** `RuleEngine` stores all alerts in `self._alerts` list indefinitely.
**Risk:** Over weeks of operation, this list grows unboundedly, eventually crashing the server.
**Fix:** Implement a "Rolling Window" in memory (keep last 1000 alerts only). relying on PostgreSQL for long-term storage.

### 2. Queue Persistence
**Current State:** `VideoProcessingQueue` is in-memory.
**Risk:** If `server.py` restarts, pending videos are forgotten.
**Fix:** Check `processed_videos` table in DB on startup to repopulate queue? Or just rely on the specific `processed` set logic I implemented (which re-scans). *Current implementation is actually fine because it re-scans files.*

### 3. Metadata Dependency
**Current State:** If `metadata.json` is missing, timestamps default to `NOW`, breaking historical analysis.
**Fix:** (Already Implemented) Enforce strict metadata loading. Fail/Warning if missing.
