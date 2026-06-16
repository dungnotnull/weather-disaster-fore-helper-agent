# CLAUDE.md â€” Weather & Natural Disaster Forecasting Agent (Folder 13)

## Agent Identity
**Name:** weather-disaster-agent  
**Tagline:** Real-time multi-hazard forecasting for any lat/lon on Earth â€” storms, floods, earthquakes, wildfires, and heatwaves, with LLM-synthesized public advisories.  
**Build Phase:** Phase 1 â€” Core Architecture & Data Collection  
**Cluster:** F â€” Domain Intelligence & Analytics Agents

---

## Problem Statement
Emergency managers, travelers, and local governments need accurate, timely, multi-source hazard intelligence for any geographic location. Existing tools are siloed: weather APIs, earthquake feeds, fire detection systems, and news services each require separate queries. This agent unifies all real-time data streams â€” satellite imagery, meteorological sensors, seismic networks, fire detection, and humanitarian news â€” into a single autonomous pipeline that produces professional-grade forecasts and actionable disaster preparedness checklists.

---

## Agent Architecture

```
User Input (lat/lon + optional radius)
          â†“
â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
â”‚  WeatherDisasterOrchestrator (agent/orchestrator.py)    â”‚
â”‚  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”  â”‚
â”‚  â”‚ DataCollector â”‚â†’ â”‚ForecastEngineâ”‚â†’ â”‚AlertManager â”‚  â”‚
â”‚  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜  â”‚
â”‚          â†“                  â†“                â†“           â”‚
â”‚  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”   â”‚
â”‚  â”‚         ReportGenerator (LLM synthesis)          â”‚   â”‚
â”‚  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜   â”‚
â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
          â†“              â†“              â†“
     LLM API        HuggingFace    External APIs
  (llm_client)   (hf_model_mgr)  (OpenMeteo/USGS/GDACS)
          â†“
  Final Forecast Report + Alerts
```

**Pipeline Steps:**
1. Accept lat/lon + radius_km from user
2. `DataCollector` â€” parallel fetch from 6 sources (OpenMeteo, USGS, NASA FIRMS, GDACS RSS, ReliefWeb, NOAA NDBC if coastal)
3. `ForecastEngine` â€” Chronos-T5 time-series on hourly weather data; Swin-Transformer on satellite tiles
4. `AlertManager` â€” multi-hazard threshold scan; SCS curve number flash flood; earthquake Mâ‰¥5 escalation
5. `ReportGenerator` â€” LLM synthesizes all signals â†’ public forecast narrative + preparedness checklist
6. Persist session to `MemoryManager` (SQLite); update `SECOND-KNOWLEDGE-BRAIN.md` weekly

---

## Module List (`agent/modules/`)

| File | Description |
|------|-------------|
| `data_collector.py` | Async parallel ingestion from OpenMeteo, USGS, NASA FIRMS, GDACS RSS, ReliefWeb; returns `CollectedData` dataclass |
| `forecast_engine.py` | Chronos-T5-Large time-series forecasting + Swin-Transformer satellite cloud classification; returns `ForecastResult` |
| `alert_manager.py` | Multi-hazard threshold engine (storm/flood/quake/fire/heat); SCS curve number flash-flood risk; 5-level alert scale |
| `report_generator.py` | LLM-powered public forecast narrative + per-hazard preparedness checklists; Markdown + JSON output |

---

## HuggingFace Models

| Model ID | Task | Why Chosen |
|----------|------|-----------|
| `amazon/chronos-t5-large` | Time-series probabilistic forecasting | State-of-the-art zero-shot forecasting; no domain fine-tuning needed; Papers with Code #1 on M4 benchmark |
| `microsoft/swin-transformer` | Satellite image cloud/storm classification | Best accuracy on ImageNet for vision; pretrained on remote sensing tasks; available in transformers |
| `BAAI/bge-large-en-v1.5` | Semantic embedding for news relevance scoring | #1 BEIR benchmark; used for ranking disaster news by proximity/relevance |
| `facebook/bart-large-cnn` | Summarize lengthy GDACS/ReliefWeb reports | Strong news summarization; widely deployed in production |
| `BAAI/bge-reranker-large` | Rerank retrieved knowledge for LLM context | Cross-encoder; highest precision@5 on BEIR |

---

## LLM API Integration

**Provider Priority:** Claude (`claude-opus-4-8`) â†’ OpenAI (`gpt-4o`) â†’ Ollama (`llama3`)

**Use cases within this agent:**
- `FORECAST_NARRATIVE_PROMPT` â€” translate ML model outputs + sensor data into plain-language 7-day public forecast
- `PREPAREDNESS_CHECKLIST_PROMPT` â€” generate event-specific emergency preparedness checklists (hurricane kit, earthquake drill, flood evacuation route)
- `SITUATION_REPORT_PROMPT` â€” synthesize multi-hazard situation report for emergency managers with risk matrix
- `RESEARCH_SYNTHESIS_PROMPT` â€” synthesize crawled papers into actionable improvement proposals

---

## Knowledge Crawl Sources

| Source | Categories | Frequency |
|--------|-----------|-----------|
| ArXiv | cs.CV, eess.SP, physics.ao-ph, cs.LG | Weekly Sunday 02:00 |
| Semantic Scholar | weather forecasting, disaster prediction, satellite imagery | Weekly |
| AMS Journal of Applied Meteorology | Applied meteorology papers | Weekly |
| Nature Climate Change | Climate extremes, disaster risk | Weekly |
| ECMWF Technical Memoranda | Numerical weather prediction advances | Weekly |
| NOAA/NASA technical reports | Remote sensing, satellite analysis | Weekly |

---

## Supporting Tools (`tools/`)

| File | Description |
|------|-------------|
| `knowledge_updater.py` | Crawls ArXiv + Semantic Scholar weekly; appends to `SECOND-KNOWLEDGE-BRAIN.md`; SHA256 deduplication |
| `llm_client.py` | Unified Claude/OpenAI/Ollama client with streaming, retry backoff, cost tracking |
| `hf_model_manager.py` | Lazy-loading singleton for Chronos-T5, Swin-Transformer, BGE-large, BART-CNN, BGE-reranker |

---

## Completed Development Tasks

- [x] Implement `DataCollector` with all 5 data sources
- [x] Implement `ForecastEngine` with Chronos-T5 + Swin heuristic fallback
- [x] Implement `AlertManager` with 8-hazard threshold system
- [x] Implement `ReportGenerator` with LLM narrative + checklists
- [x] Implement `MemoryManager` SQLite persistence
- [x] Implement `knowledge_updater.py` ArXiv + S2 pipeline
- [x] Implement `llm_client.py` with Claude/OpenAI/Ollama chain
- [x] Implement `hf_model_manager.py` with lazy loading
- [x] Write CLI + FastAPI server in `main.py`
- [x] Docker Compose deployment
- [x] 44 automated tests + 8 E2E test scenarios
- [x] README.md, LICENSE, .gitignore, pyproject.toml for open-source

