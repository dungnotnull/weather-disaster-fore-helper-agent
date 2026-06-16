# PROJECT-detail.md — Weather & Natural Disaster Forecasting Agent

## Executive Summary
The weather-disaster-agent is a production-grade autonomous AI agent that accepts any latitude/longitude coordinate and delivers a comprehensive multi-hazard forecast within 60 seconds. It simultaneously ingests real-time data from 5+ authoritative sources, applies probabilistic ML forecasting, evaluates 8 hazard categories against configurable thresholds, and synthesizes the findings into plain-language public bulletins using Claude API. The longer the agent runs, the more capable it becomes via a weekly research paper crawl that continuously updates its knowledge base.

## Problem Statement
Weather-related disasters cause ~$313 billion in economic losses annually (Munich Re, 2023). Most existing tools are siloed: NWS/MetOffice provide weather, USGS handles earthquakes, NASA FIRMS handles wildfires, and GDACS aggregates news — but no single tool provides unified multi-hazard intelligence with LLM-synthesized guidance for any global coordinate. This agent fills that gap with a unified pipeline accessible via REST API or CLI.

## Target Users & Use Cases

| User | Trigger | Agent Output |
|------|---------|-------------|
| Emergency manager | Input lat/lon of affected region | SITREP with threat matrix, resource recommendations |
| Traveler | Input destination coordinates | 7-day forecast + preparedness checklist |
| Local government | Monitor home region hourly | Alert-level dashboard + LLM public advisory |
| Researcher | Study historical alert patterns | Session history + alert_history API |
| App developer | Integrate into mobile app | REST API at `/api/v1/forecast` |

## Agent Architecture

```
User (lat, lon, radius_km)
         ↓
[WeatherDisasterOrchestrator]
         ↓ asyncio.gather (Step 1)
┌────────────────────────────────────────────────────────────┐
│  DataCollector (5 parallel sources)                        │
│  ├── OpenMeteo API    → WeatherData (7-day forecast)        │
│  ├── USGS FDSNWS      → EarthquakeData[] (M≥3, 7 days)     │
│  ├── NASA FIRMS VIIRS → FireData[] (last 24h hotspots)     │
│  ├── GDACS RSS        → NewsItem[] (global disasters)       │
│  └── ReliefWeb API    → NewsItem[] (humanitarian reports)   │
└────────────────────────────────────────────────────────────┘
         ↓ CollectedData
[ForecastEngine] (Step 2)
  ├── Chronos-T5-Large → TimeSeriesForecast ×3 (temp/precip/wind)
  ├── Swin-Transformer → SatelliteAnalysis (storm/cyclone classification)
  └── Heuristic fallback if HuggingFace unavailable
         ↓ ForecastResult
[AlertManager] (Step 3) — 8 hazard categories
  ├── extreme_heat      (temp_max threshold + UV index)
  ├── extreme_cold      (temp_min threshold)
  ├── heavy_rain        (3-tier: WATCH/WARNING/EMERGENCY)
  ├── strong_wind       (gale/storm/hurricane thresholds)
  ├── storm_surge       (wind + low pressure coastal)
  ├── flash_flood       (SCS Curve Number runoff estimation)
  ├── earthquake        (M≥5 from USGS, tsunami flag)
  └── wildfire          (NASA FIRMS FRP + density)
         ↓ AlertSummary (level 1–5)
[ReportGenerator] (Step 4) — LLM synthesis
  ├── FORECAST_NARRATIVE_PROMPT → Claude → public forecast bulletin
  ├── PREPAREDNESS_CHECKLIST_PROMPT → actionable emergency checklist
  ├── SITUATION_REPORT_PROMPT → emergency manager SITREP (level≥4 only)
  └── Fallback templates if LLM unavailable
         ↓ ForecastReport
[MemoryManager] (Step 5) — SQLite WAL persistence
  ├── forecast_sessions: all pipeline inputs/outputs
  ├── alert_history: deduplicated hazard alerts
  └── knowledge_hashes: paper deduplication
         ↓
Final Output: JSON dict with session_id, alerts, forecast, report, raw_markdown
```

## Full Module Catalog

### `agent/modules/data_collector.py`
**Responsibility:** Async parallel data ingestion from all external APIs  
**Inputs:** `latitude`, `longitude`, `radius_km`  
**Outputs:** `CollectedData` (weather, earthquakes, fires, news_items, collection_errors)  
**Tools called:** `aiohttp.ClientSession`, USGS FDSNWS, OpenMeteo, NASA FIRMS CSV, GDACS RSS, ReliefWeb  
**Quality gates:**
- Each source wrapped in `asyncio.gather(*tasks, return_exceptions=True)` — no source can block others
- Request timeout: 30s per source
- Earthquakes: filter M≥3.0, within radius_km, last 7 days, max 20

### `agent/modules/forecast_engine.py`
**Responsibility:** ML time-series forecasting and satellite analysis  
**Inputs:** `WeatherData` (48h hourly data), optional satellite image path  
**Outputs:** `ForecastResult` (temperature, precipitation, wind forecasts + satellite analysis)  
**Tools called:** `HFModelManager.forecast_timeseries()` (Chronos-T5), `HFModelManager.classify_image()` (Swin)  
**Quality gates:**
- `data_quality_score = min(n_hours_available / 48, 1.0)` — surfaces data gaps
- Heuristic fallback if Chronos/Swin unavailable (linear extrapolation, meteorological rules)
- Precipitation forecast clipped to ≥ 0

### `agent/modules/alert_manager.py`
**Responsibility:** Multi-hazard threshold evaluation, SCS-CN flash flood, deduplication  
**Inputs:** `WeatherData`, `[EarthquakeData]`, `[FireData]`, `ForecastResult`  
**Outputs:** `AlertSummary` (active_alerts[], max_level, life_safety_risk, recommended_actions)  
**Tools called:** None (pure Python, rule-based)  
**Quality gates:**
- `_deduplicate()` keeps only highest alert per hazard type
- Alert levels: INFO(1) → ADVISORY(2) → WATCH(3) → WARNING(4) → EMERGENCY(5)
- `life_safety_risk = True` when max_level_int ≥ 4

### `agent/modules/report_generator.py`
**Responsibility:** LLM-powered public forecast narrative, preparedness checklist, SITREP  
**Inputs:** `WeatherData`, `ForecastResult`, `AlertSummary`, `[NewsItem]`, location name  
**Outputs:** `ForecastReport` (headline, narrative, checklist, SITREP, raw_markdown)  
**Tools called:** `UnifiedLLMClient.complete()`, `HFModelManager.summarize()` (BART)  
**Quality gates:**
- FORECAST_NARRATIVE_PROMPT always called when weather_data != None
- PREPAREDNESS_CHECKLIST_PROMPT only when active_alerts > 0
- SITUATION_REPORT_PROMPT only when max_level_int ≥ 4
- Fallback template used when LLM fails — includes raw sensor values

## HuggingFace Model Selection

| Model | Task | Why Chosen | Score | Alternative |
|-------|------|-----------|-------|-------------|
| `amazon/chronos-t5-large` | Zero-shot time-series forecasting | #1 on M4 zero-shot benchmark (Ansari et al. 2024); no domain fine-tuning needed | M4 MAE SOTA | informer, PatchTST |
| `microsoft/swin-transformer` | Satellite image classification | SOTA ImageNet (83.5% top-1); applicable to cloud pattern classification | 83.5% | ViT, ConvNeXt |
| `BAAI/bge-large-en-v1.5` | News/paper semantic search | #1 BEIR nDCG@10 = 54.29; used to retrieve relevant disaster news | 54.29 | E5-large, GTE |
| `BAAI/bge-reranker-large` | Cross-encoder reranking | Highest precision@5 on BEIR reranking; improves news relevance | 60.1 | monoT5, RankGPT |
| `facebook/bart-large-cnn` | Disaster report summarization | ROUGE-1 44.16 on CNN/DM; standard for news summarization | 44.16 | Pegasus, T5 |

## LLM API Integration Spec

**Provider chain:** `claude-opus-4-8` → `gpt-4o` → `ollama/llama3`

| Prompt | Task | Max tokens | Fallback |
|--------|------|-----------|---------|
| FORECAST_NARRATIVE_PROMPT | 7-day public forecast | 1500 | Template with raw values |
| PREPAREDNESS_CHECKLIST_PROMPT | Emergency checklist | 1000 | Static 6-item checklist |
| SITUATION_REPORT_PROMPT | SITREP for managers | 800 | Empty dict (not critical path) |
| Research synthesis | Knowledge update | 800 | Not used — crawl always saves raw papers |

**Token budget estimate per forecast call:** ~2000 input + ~1500 output = ~3500 tokens = ~$0.05 at claude-opus-4-8 rates

## E2E Execution Flow

1. **Receive input:** `lat, lon, radius_km, location_name`
2. **Generate session ID:** `uuid4()[:12]`
3. **Data collection (parallel):** `asyncio.gather(OpenMeteo, USGS, FIRMS, GDACS, ReliefWeb)`
4. **Handle partial failures:** each failed source logged to `collection_errors`; pipeline continues
5. **Forecast engine:** Chronos-T5 on 48h temp/precip/wind arrays; Swin or heuristic satellite
6. **Alert evaluation:** 8 hazard checkers; deduplicate to highest per type; set life_safety_risk
7. **LLM narrative:** Build prompt with all data → Claude API → parse JSON response → fallback on error
8. **Preparedness checklist:** If alerts > 0 → LLM checklist prompt
9. **SITREP:** If max_level ≥ WARNING → LLM SITREP
10. **Markdown rendering:** Assemble report sections with alert badges
11. **SQLite persistence:** Save session, alerts to DB
12. **Return:** Complete JSON with all outputs and raw_markdown

## Quality Gates

1. **Data freshness gate:** `collection_errors` length surfaced in response; `confidence=LOW` if weather unavailable
2. **Alert deduplication gate:** Only one alert per hazard type (highest level wins)
3. **Life-safety priority gate:** `life_safety_risk=True` immediately surfaced in API response top level
4. **LLM fallback gate:** If all 3 providers fail, template-based report returned without crashing
5. **Session persistence gate:** Every call saved to SQLite even on LLM failure
6. **Report word count gate:** `raw_markdown` must be non-empty (falls back to JSON dump if all else fails)
7. **SCS-CN validation gate:** CN clamped to [30, 98]; prevents division-by-zero in runoff formula

## Key Design Decisions

1. **OpenMeteo instead of proprietary APIs:** Free, no API key, global coverage, 7-day forecast, hourly resolution — eliminates cost barrier
2. **Parallel data collection via asyncio.gather:** Reduces total collection time from ~5× sequential to max(source_times); partial failures don't block pipeline
3. **SCS-CN for flash flood:** Physically-based method that requires only precipitation input (no soil moisture sensor needed); well-validated for developing countries
4. **Chronos-T5 zero-shot:** Avoids domain fine-tuning; works immediately on any location's time-series without training data
5. **5-level alert scale (INFO→EMERGENCY):** Aligned with WMO/NWS standard terminology; allows downstream applications to filter by level
6. **SITREP only at WARNING+ level:** Limits expensive LLM calls to scenarios that actually require decision-maker attention
7. **Heuristic satellite analysis from weather fields:** When Sentinel-2 tiles unavailable (requires account), meteorological proxy (cloud+wind+pressure) provides storm signature detection

## Test Scenarios
See `tests/test-scenarios.md` for 8 detailed end-to-end scenarios including tropical storm, earthquake+tsunami, wildfire, graceful degradation, flash flood, knowledge dedup, extreme heat, and REST API validation.
