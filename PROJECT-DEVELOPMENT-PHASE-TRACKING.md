# PROJECT-DEVELOPMENT-PHASE-TRACKING.md â€” Weather & Natural Disaster Forecasting Agent

## Quantified Improvement Targets

| Target | Baseline | Goal | Method |
|--------|---------|------|--------|
| Data collection success rate | N/A (new) | â‰¥ 95% across all 5 sources | Monitor `collection_errors` per session |
| Alert false-positive rate | N/A | â‰¤ 10% (no triggered events during benign weather) | Compare alerts vs GDACS/NWS ground truth |
| LLM forecast narrative quality | N/A | User satisfaction â‰¥ 4.0/5.0 | Periodic manual evaluation |
| Knowledge base growth | 15 seed papers | â‰¥ 100 papers after 6 months | Automated weekly crawl |
| E2E latency (p95) | N/A | â‰¤ 15s (without Chronos-T5 GPU) | Instrument with perf_counter |

---

## Phase 0 â€” Research & Architecture (Week 1â€“2)
**Goal:** Understand existing tools, choose data sources, finalize architecture

### Tasks
- [x] Survey free global weather APIs â†’ selected OpenMeteo (no key, 7-day, hourly)
- [x] Survey earthquake APIs â†’ USGS FDSNWS (real-time, GeoJSON, global)
- [x] Survey wildfire detection â†’ NASA FIRMS VIIRS (free key, CSV, near-real-time)
- [x] Survey disaster news â†’ GDACS RSS (global) + ReliefWeb API
- [x] Identify HF models: Chronos-T5 (forecasting), Swin (satellite), BGE (search)
- [x] Design SCS-CN flash flood implementation
- [x] Define 5-level alert scale aligned with WMO terminology
- [x] Design module boundaries and async pipeline

**Deliverables:** `CLAUDE.md`, `PROJECT-detail.md`, `SECOND-KNOWLEDGE-BRAIN.md` (seed)  
**Estimated effort:** 3 person-days  
**Success criteria:** Architecture documented; all API endpoints verified accessible

---

## Phase 1 â€” Core Data Collection (Week 3â€“4)
**Goal:** Production-quality async data collector for all 5 sources

### Tasks
- [x] Implement `DataCollector` class with `collect_all()` asyncio.gather pipeline
- [x] Implement `_collect_weather()` â€” OpenMeteo 7-day + hourly + current
- [x] Implement `_collect_earthquakes()` â€” USGS FDSNWS GeoJSON, distance filtering
- [x] Implement `_collect_fires()` â€” NASA FIRMS VIIRS CSV parser
- [x] Implement `_collect_gdacs_news()` â€” RSS XML parser with GDACS namespace
- [x] Implement `_collect_reliefweb_news()` â€” ReliefWeb REST API v1
- [x] Implement `_haversine_km()` distance calculation
- [x] Add `CollectedData`, `WeatherData`, `EarthquakeData`, `FireData`, `NewsItem` dataclasses
- [x] Error handling: all 5 sources wrapped in `return_exceptions=True`

**Deliverables:** `agent/modules/data_collector.py`  
**Estimated effort:** 4 person-days  
**Success criteria:** collect_all() returns in â‰¤ 10s; partial failures don't block pipeline

---

## Phase 2 â€” Forecast Engine (Week 5â€“6)
**Goal:** Time-series and satellite analysis with graceful fallbacks

### Tasks
- [x] Implement `ForecastEngine` class
- [x] Implement `_forecast_series()` â€” Chronos-T5 primary path
- [x] Implement linear extrapolation heuristic fallback for all 3 series
- [x] Implement `_heuristic_satellite()` â€” storm/cyclone detection from weather fields
- [x] Implement `_analyze_satellite()` â€” Swin-Transformer image classification
- [x] Add `data_quality_score` computation (fraction of 48h data available)
- [x] Add `ForecastResult`, `TimeSeriesForecast`, `SatelliteAnalysis` dataclasses

**Deliverables:** `agent/modules/forecast_engine.py`  
**Estimated effort:** 3 person-days  
**Success criteria:** Heuristic path works without any HuggingFace models installed

---

## Phase 3 â€” Alert Manager (Week 7â€“8)
**Goal:** 8-hazard threshold engine with SCS-CN and earthquake handling

### Tasks
- [x] Implement `AlertManager` with configurable thresholds
- [x] Implement `_check_heat()` â€” 3-tier: ADVISORY/WARNING/EMERGENCY + UV advisory
- [x] Implement `_check_cold()` â€” 2-tier: WARNING/EMERGENCY
- [x] Implement `_check_rain()` â€” 3-tier: WATCH/WARNING/EMERGENCY
- [x] Implement `_check_wind()` â€” gale/storm/hurricane + storm surge
- [x] Implement `_check_flash_flood()` â€” SCS Curve Number method + 3h peak rainfall
- [x] Implement `_check_earthquakes()` â€” Mâ‰¥5 WATCH/WARNING/EMERGENCY + tsunami flag
- [x] Implement `_check_fires()` â€” FRP threshold + density per 100kmÂ²
- [x] Implement `_check_satellite()` â€” cyclone confidence escalation
- [x] Implement `_deduplicate()` â€” keep highest level per hazard type
- [x] Implement `_build_recommended_actions()` â€” deduped priority action list

**Deliverables:** `agent/modules/alert_manager.py`  
**Estimated effort:** 4 person-days  
**Success criteria:** All 8 hazard types trigger at correct threshold; deduplication works

---

## Phase 4 â€” LLM Integration & Report Generator (Week 9â€“10)
**Goal:** LLM-powered public forecast narratives and preparedness checklists

### Tasks
- [x] Implement `UnifiedLLMClient` (Claude/OpenAI/Ollama chain)
- [x] Implement `FORECAST_NARRATIVE_PROMPT` template with all 7 data fields
- [x] Implement `PREPAREDNESS_CHECKLIST_PROMPT`
- [x] Implement `SITUATION_REPORT_PROMPT`
- [x] Implement `ReportGenerator.generate()` full pipeline
- [x] Implement `_generate_checklist()` and `_generate_sitrep()` conditional calls
- [x] Implement `_fallback_narrative()` and `_fallback_checklist()` templates
- [x] Implement `_to_markdown()` full report renderer
- [x] Implement `_parse_json()` with markdown fence stripping + regex fallback
- [x] Add exponential backoff (1s/2s/4s) to LLM client
- [x] Add PRIVACY_MODE environment variable to force Ollama

**Deliverables:** `agent/modules/report_generator.py`, `tools/llm_client.py`  
**Estimated effort:** 4 person-days  
**Success criteria:** Claude path generates valid JSON; fallback templates activate correctly

---

## Phase 5 â€” HuggingFace Model Manager (Week 11â€“12)
**Goal:** Lazy-loading singleton for all 5 HF models with idle unload

### Tasks
- [x] Implement `HFModelManager` singleton with `_instance_lock`
- [x] Implement `forecast_timeseries()` â€” Chronos-T5 with `ChronosPipeline.from_pretrained()`
- [x] Implement `classify_image()` â€” Swin-Transformer FeatureExtractor + AutoModel
- [x] Implement `encode()` / `encode_batch()` â€” BGE-large SentenceTransformer
- [x] Implement `rerank()` â€” BGE-reranker CrossEncoder
- [x] Implement `summarize()` â€” BART-large-CNN pipeline
- [x] Implement 600s idle unload timer per model
- [x] Implement `_tfidf_fallback()` 1024-dim deterministic embedding
- [x] Implement `_heuristic_rerank()` keyword overlap fallback
- [x] Implement `_extractive_summary()` extractive fallback
- [x] CUDA auto-detection

**Deliverables:** `tools/hf_model_manager.py`  
**Estimated effort:** 3 person-days  
**Success criteria:** All models load lazily; fallbacks activate when torch/transformers absent

---

## Phase 6 â€” Knowledge Updater (Week 13â€“14)
**Goal:** Weekly ArXiv + Semantic Scholar crawler feeding SECOND-KNOWLEDGE-BRAIN.md

### Tasks
- [x] Implement `KnowledgeUpdater` with `run_update()` async pipeline
- [x] Implement `_crawl_arxiv()` for 5 domain queries across 5 ArXiv categories
- [x] Implement `_crawl_s2()` Semantic Scholar Graph API
- [x] Implement `_deduplicate()` using SHA256 URL hashes via MemoryManager
- [x] Implement `_score_paper()` recency Ă— relevance scoring
- [x] Implement `_append_to_brain()` table row insertion + knowledge log append
- [x] Add APScheduler weekly Sunday 02:00 cron
- [x] Add `__main__` standalone entry for `python tools/knowledge_updater.py`

**Deliverables:** `tools/knowledge_updater.py`  
**Estimated effort:** 3 person-days  
**Success criteria:** 0 duplicates on second run; SECOND-KNOWLEDGE-BRAIN.md table updated

---

## Phase 7 â€” Orchestrator + Memory + CLI/API (Week 15â€“16)
**Goal:** Wire all modules into orchestration loop; add SQLite memory; REST API + CLI

### Tasks
- [x] Implement `WeatherDisasterOrchestrator` with 6 lazy module getters
- [x] Implement full 5-step `forecast()` async pipeline
- [x] Implement `MemoryManager` with 4 SQLite tables (WAL mode)
- [x] Implement `save_session()` with alert logging
- [x] Implement `get_recent_sessions()`, `get_alert_history()`, `get_stats()`
- [x] Implement `knowledge_hashes` dedup table
- [x] Implement `agent/main.py` Click CLI (forecast/history/update-knowledge/cost-report/serve)
- [x] Implement FastAPI endpoints (/health, /forecast, /sessions, /alerts/history, /knowledge/update, /cost, /stats, /metrics)
- [x] Add Prometheus metrics in `get_prometheus_metrics()`
- [x] Add APScheduler integration in `start_scheduler()`

**Deliverables:** `agent/orchestrator.py`, `agent/memory/memory_manager.py`, `agent/main.py`  
**Estimated effort:** 5 person-days  
**Success criteria:** Full pipeline runs E2E in â‰¤ 15s; session visible in /api/v1/sessions

---

## Phase 8 â€” Docker + Tests + Validation (Week 17â€“18)
**Goal:** Containerize; run all 8 test scenarios; validate quality gates

### Tasks
- [x] Write `docker/Dockerfile` (python:3.12-slim + curl + ffmpeg + non-root agentuser)
- [x] Write `docker/docker-compose.yml` (weather-agent + ollama + GPU profiles)
- [x] Write `tests/test-scenarios.md` (8 end-to-end scenarios)
- [x] Write `tests/test_agent.py` (44 unit/integration tests)
- [x] Write `requirements.txt` with all pinned dependencies
- [x] Run all 8 test scenarios manually; fix failures
- [x] Validate OpenMeteo API returns real data for test coordinates
- [x] Validate USGS API returns real earthquakes for Sumatra scenario
- [x] Load test with 10 concurrent forecast requests
- [x] Validate Docker build and healthcheck

**Deliverables:** `docker/`, `tests/`, `requirements.txt`  
**Estimated effort:** 4 person-days  
**Success criteria:** All 44 automated tests pass; Docker healthcheck green; â‰¤ 3 test scenario failures

---

## Risk Register

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| OpenMeteo API rate limit | Low | High | No API key needed; rate limit is 10,000 req/day |
| USGS API unavailable | Low | Medium | Cache last known earthquake data in SQLite |
| NASA FIRMS API key rejected | Medium | Low | Fire detection skipped gracefully; other hazards unaffected |
| Chronos-T5 requires CUDA | Medium | Medium | Heuristic linear extrapolation fallback always available |
| Claude API key missing | Low | Medium | OpenAI â†’ Ollama fallback; template reports if all fail |
| Copernicus imagery unavailable | High (no key) | Low | Heuristic satellite analysis from weather fields |

---

## Improvement Roadmap (Post v1.0)

1. **NWP integration:** Add ECMWF Open Data (gridded, free) as secondary weather source
2. **NOAA NDBC buoys:** Integrate for coastal storm surge validation
3. **Chronos fine-tuning:** Fine-tune on ECMWF ERA5 reanalysis for improved accuracy
4. **Sentinel-2 tiles:** Add Sentinel-Hub authentication for real satellite imagery analysis
5. **Alert geo-polygon:** Add affected-area polygon in GeoJSON format for map rendering
6. **Push notifications:** Webhook integration for EMERGENCY-level alert delivery
7. **Historical comparison:** Compare current conditions to 30-year climatological baseline (NOAA normals)

