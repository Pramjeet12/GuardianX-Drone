# 🔄 Drone Security Agent - Detailed System Flowcharts

This document allows you to visualize the logic and data flow of the system using detailed box-and-arrow diagrams. Each flow represents the actual execution path found in the codebase.

---

## 1. Main Frame Processing Pipeline

This flow runs for every 1 second of video (1 FPS).

```mermaid
flowchart TB
    START((Start Frame)) --> INPUT[Get Video Frame & Timestamp]
    INPUT --> TELEMETRY[Get Telemetry for Timestamp<br/>(Lat, Lon, Alt, Zone)]
    TELEMETRY --> YOLO[Run YOLOv8 Detection]
    
    YOLO --> CHECK_OBJ{Objects Detected?}
    
    CHECK_OBJ -- No --> EMPTY[Create Empty Frame Object]
    EMPTY --> SAVE_EMPTY[Save to Postgres: frames table]
    SAVE_EMPTY --> END_EMPTY((End Frame))

    CHECK_OBJ -- Yes --> CAPTION[Generate BLIP Caption<br/>(Image to Text)]
    CAPTION --> EMBED_TEXT[Generate Sentence Embedding<br/>(Text to Vector)]
    
    EMBED_TEXT --> CLIP_LOOP[Loop via Detections]
    
    subgraph CLIP_PROCESS [Re-ID Processing]
        CLIP_LOOP --> CHECK_TYPE{Is Person/Vehicle?}
        CHECK_TYPE -- Yes --> CROP[Crop Object Image]
        CROP --> CLIP_EMBED[Generate CLIP Embedding]
        CLIP_EMBED --> STORE_TEMP[Store in Temp Dict]
        CHECK_TYPE -- No --> NEXT_DET[Next Detection]
        STORE_TEMP --> NEXT_DET
    end
    
    NEXT_DET --> DISK[Save Frame Image to Disk]
    DISK --> PG_FRAME[Save Metadata to Postgres: frames table]
    
    PG_FRAME --> RULES[Evaluate Standard Rules<br/>(Loitering, Restricted Zone)]
    
    RULES --> DEDUP_LOOP[Loop Temp Embeddings]
    
    subgraph DEDUP_PROCESS [Deduplication & Re-ID]
        DEDUP_LOOP --> REID_RULE[Evaluate Repeated Object Rule]
        REID_RULE --> CHECK_CACHE{Matches Last Alert?}
        CHECK_CACHE -- Yes --> SKIP_ALERT[Skip Alert Generation]
        CHECK_CACHE -- No --> GEN_ALERT[Generate Repeated Alert]
        GEN_ALERT --> UPDATE_CACHE[Update Cache]
    end
    
    UPDATE_CACHE --> CHROMA_IMG[Save Image Embedding to ChromaDB]
    SKIP_ALERT --> CHROMA_IMG
    
    CHROMA_IMG --> CHROMA_TXT[Save Text Embedding to ChromaDB]
    CHROMA_TXT --> SAVE_APPS[Save Appearances to Postgres]
    SAVE_APPS --> SAVE_ALERTS[Save Alerts to Postgres]
    SAVE_ALERTS --> END((End Frame))

    style CHECK_OBJ fill:#ffeb3b,stroke:#333
    style CHECK_TYPE fill:#ffeb3b,stroke:#333
    style CHECK_CACHE fill:#ffeb3b,stroke:#333
```

---

## 2. Detection & Model Logic

Detailed look at how YOLO, BLIP, and CLIP interact.

```mermaid
flowchart TB
    FRAME[Raw Video Frame] --> YOLO[YOLOv8 Detection]
    YOLO --> DETS[List of Detections]
    
    DETS --> DECISION{Is List Empty?}
    
    DECISION -- Yes --> BYPASS[Bypass Heavy Models]
    BYPASS --> META[Create Metadata Only]
    
    DECISION -- No --> BLIP_CALL[Call BLIP Service]
    BLIP_CALL --> CAPTION[Generated Caption]
    
    DECISION -- No --> FILTER[Filter Detections]
    FILTER --> SET{Type in:<br/>car, truck, bus,<br/>motorcycle, person?}
    
    SET -- Yes --> CROP[Crop Bounding Box]
    CROP --> CLIP_CALL[Call CLIP Model]
    CLIP_CALL --> VECTOR[512-dim Vector]
    VECTOR --> MEMORY[Hold in Memory for Rules]
    
    SET -- No --> IGNORE[Ignore for Re-ID]
    
    style DECISION fill:#ffeb3b,stroke:#333
    style SET fill:#ffeb3b,stroke:#333
    style BYPASS fill:#ffccbc,stroke:#333
    style BLIP_CALL fill:#c8e6c9,stroke:#333
    style CLIP_CALL fill:#e1bee7,stroke:#333
```

---

## 3. Database Write Flow

Visualizing where data goes after processing.

```mermaid
flowchart LR
    subgraph PROCESS [Processing Output]
        FRAME_OBJ[ProcessedFrame Object]
        IMG_VEC[CLIP Image Vectors]
        TXT_VEC[Caption Vectors with frameId]
        APP_OBJ[VehicleAppearance Object]
        ALERT_OBJ[Alert Object]
        EVENT_OBJ[SecurityEvent Object]
    end

    subgraph POSTGRES [PostgreSQL Tables]
        TBL_FRAMES[(frames)]
        TBL_APPS[(vehicle_appearances)]
        TBL_ALERTS[(alerts)]
        TBL_EVENTS[(events)]
    end

    subgraph CHROMA [ChromaDB Collections]
        COL_IMG[(image_embeddings)]
        COL_TXT[(text_embeddings)]
    end

    FRAME_OBJ -->|Insert| TBL_FRAMES
    IMG_VEC -->|Upsert with Metadata| COL_IMG
    TXT_VEC -->|Upsert with Metadata| COL_TXT
    APP_OBJ -->|Insert| TBL_APPS
    ALERT_OBJ -->|Merge/Update| TBL_ALERTS
    EVENT_OBJ -->|Merge/Update| TBL_EVENTS
```

---

## 4. Rule Engine Logic

The specific flow for determining if an alert should be triggered.

```mermaid
flowchart TB
    INPUT[Input: ProcessedFrame] --> ZONE_CHECK{Is in Restricted Zone?}
    
    ZONE_CHECK -- Yes --> R_ALERT[Trigger Restricted Zone Alert]
    
    INPUT --> NIGHT_CHECK{Is Night Time?<br/>00:00 - 05:00}
    NIGHT_CHECK -- Yes --> N_ALERT[Trigger Night Activity Alert]
    
    INPUT --> LOITER_UPDATE[Update Zone Presence Tracker]
    LOITER_UPDATE --> TIME_CHECK{Duration >= 3 mins?}
    TIME_CHECK -- Yes --> L_ALERT[Trigger Loitering Alert]
    
    INPUT --> EMBED_CHECK[Input: Current Embeddings]
    EMBED_CHECK --> DB_SEARCH[ChromaDB Similarity Search]
    DB_SEARCH --> SIM_CHECK{Similarity >= 85%?}
    
    SIM_CHECK -- Yes --> DEDUP_CHECK{Similarity to<br/>Last Alert >= 90%?}
    
    DEDUP_CHECK -- No --> REID_ALERT[Trigger Repeated Object Alert]
    DEDUP_CHECK -- Yes --> SUPPRESS[Suppress Duplicate Alert]
    
    R_ALERT --> COOLDOWN{Check Cooldown}
    N_ALERT --> COOLDOWN
    L_ALERT --> COOLDOWN
    REID_ALERT --> COOLDOWN
    
    COOLDOWN -- Ready --> FINAL[Return Alert Object]
    COOLDOWN -- Wait --> DROP[Drop Alert]

    style ZONE_CHECK fill:#ffeb3b,stroke:#333
    style NIGHT_CHECK fill:#ffeb3b,stroke:#333
    style TIME_CHECK fill:#ffeb3b,stroke:#333
    style SIM_CHECK fill:#ffeb3b,stroke:#333
    style DEDUP_CHECK fill:#ff9800,stroke:#333
```

---

## 5. User Query Processing Flow

How the system handles natural language questions.

```mermaid
flowchart TB
    USER["User: Show me truck events today"] --> PARSER[LLM: Parse Query Intent]
    PARSER --> INTENT{Intent Type}
    
    INTENT -- "Alert Search" --> GET_ALERTS[DB: get_alerts]
    INTENT -- "Object Search" --> GET_FRAMES[DB: get_frames_by_object]
    INTENT -- "Summary" --> GET_SUMMARY[DB: get_events_for_summary]
    
    GET_ALERTS --> CONTEXT[Context Builder]
    GET_FRAMES --> CONTEXT
    GET_SUMMARY --> CONTEXT
    
    PARSER --> VEC_SEARCH[ChromaDB: search_by_text]
    VEC_SEARCH --> CONTEXT
    
    CONTEXT --> PROMPT[Construct LLM Prompt]
    PROMPT --> GPT[Call GPT-3.5]
    GPT --> RESPONSE[Generate Natural Language Answer]
    RESPONSE --> USER_OUT[Return to User]
    
    style INTENT fill:#ffeb3b,stroke:#333
```
---

## 6. Video Summary Generation Flow

The specific logic for generating AI video summaries.

```mermaid
flowchart TB
    REQUEST["Request: Summarize drone_01"] --> EXTRACT[Extract: drone_id, time_range]
    
    EXTRACT --> FETCH_EVENTS[Postgres: get_events_for_summary]
    EXTRACT --> FETCH_ALERTS[Postgres: get_alerts]
    
    FETCH_EVENTS --> CHECK_DATA{Has Data?}
    FETCH_ALERTS --> CHECK_DATA
    
    CHECK_DATA -- No --> RETURN_EMPTY["Return 'No activity' message"]
    
    CHECK_DATA -- Yes --> BUILD_STATS[Compute Statistics]
    BUILD_STATS --> MAP_ZONES[Map Zones Covered]
    BUILD_STATS --> COUNT_SEVERITY[Count Severity Levels]
    
    COUNT_SEVERITY --> FORMAT_JSON[Format Events to JSON]
    FORMAT_JSON --> MAKE_PROMPT[Construct Detailed Prompt]
    
    MAKE_PROMPT --> LLM_CALL[Call LLM]
    LLM_CALL --> PARSE_OUTPUT[Receive Markdown Summary]
    
    PARSE_OUTPUT --> SECTION_1[Executive Summary]
    PARSE_OUTPUT --> SECTION_2[Key Incidents]
    PARSE_OUTPUT --> SECTION_3[Zone Activity]
    
    SECTION_3 --> FINAL_DOC[Complete Summary Document]
    
    style CHECK_DATA fill:#ffeb3b,stroke:#333
```
