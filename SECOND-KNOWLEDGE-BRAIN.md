# SECOND-KNOWLEDGE-BRAIN.md — Weather & Natural Disaster Forecasting Agent

> **Self-Improving Knowledge Base** — Updated weekly via `tools/knowledge_updater.py`.
> The more this agent runs, the more accurate and capable its forecasts become.

---

## Core Concepts & Frameworks

### Numerical Weather Prediction (NWP)
NWP models solve physics equations governing atmospheric dynamics. Modern operational systems (ECMWF IFS, NOAA GFS, NCEP NAM) use ensemble methods to quantify forecast uncertainty. Data assimilation (4D-Var, EnKF) integrates observations into model initial states. Deep learning is increasingly used as emulators (FourCastNet, Pangu-Weather, GraphCast) that run 10,000× faster than NWP with comparable 10-day accuracy.

### Multi-Hazard Framework
The UNDRR Sendai Framework (2015–2030) mandates multi-hazard risk assessment. Key hazard categories: hydro-meteorological (floods, storms, droughts, heatwaves), geophysical (earthquakes, tsunamis, volcanic eruptions), and anthropogenic-influenced (wildfires, landslides). Each hazard has distinct observation systems, early warning thresholds, and response protocols.

### SCS Curve Number Method
The NRCS Soil Conservation Service (SCS) Curve Number method estimates direct runoff from precipitation:
- S = (25400/CN) − 254 (potential maximum retention, mm)
- Initial abstraction Ia = 0.2 × S
- Runoff Q = (P − Ia)² / (P + 0.8 × S) when P > Ia; Q = 0 otherwise
- CN ranges: 30 (open forest/sandy soil) to 98 (impervious pavement). Urban suburban ≈ 75.

### Earthquake Magnitude Scales
- Richter/ML: local magnitude, valid 0–6.5 within 600km
- Mw (Moment Magnitude): preferred for M > 5; based on seismic moment (force × slip area)
- Tsunami risk threshold: Mw ≥ 7.0 at depth < 70km near subduction zones
- P-wave / S-wave early warning: S−P arrival time gives distance (8 km/s vs 4.5 km/s)

### Wildfire Radiative Power (FRP)
NASA FIRMS VIIRS provides Fire Radiative Power (MW) — energy emitted by active fires.
High-confidence fires: brightness temperature > 335K (day) or 310K (night) + adjacent pixel tests.
FRP > 50 MW = significant fire; > 500 MW = extreme fire event.

---

## Key Research Papers

| Title | Authors | Year | Venue | Link | Key Finding | Relevance |
|-------|---------|------|-------|------|------------|-----------|
| GraphCast: Learning skillful medium-range global weather forecasting | Lam et al. | 2023 | Science | [Link](https://arxiv.org/abs/2212.12794) | GNN-based NWP matches ECMWF in 10-day forecast; 1M× faster | Core: deep learning NWP |
| Pangu-Weather: A 3D High-Resolution Model for Fast and Accurate Global Weather Forecast | Bi et al. | 2023 | Nature | [Link](https://arxiv.org/abs/2211.02556) | Transformer-based NWP outperforms ECMWF on 24h forecasts | Core: Transformer NWP |
| FourCastNet: A Global Data-driven High-resolution Weather Model | Pathak et al. | 2022 | ArXiv | [Link](https://arxiv.org/abs/2202.11214) | SFNO-based weather emulator for global forecasting | Core: FNO weather |
| Aurora: A Foundation Model of the Atmosphere | Bodnar et al. | 2024 | ArXiv | [Link](https://arxiv.org/abs/2405.13063) | LLM-scale foundation model for atmospheric science | Foundation model |
| Chronos: Learning the Language of Time Series | Ansari et al. | 2024 | ArXiv | [Link](https://arxiv.org/abs/2403.07815) | T5-based probabilistic forecaster; zero-shot SOTA on M4 benchmark | Core: Chronos-T5 |
| Deep learning for precipitation nowcasting: a benchmark and a new model | Shi et al. | 2017 | NeurIPS | [Link](https://arxiv.org/abs/1706.03458) | ConvLSTM outperforms optical flow for radar nowcasting | Precipitation |
| Swin Transformer: Hierarchical Vision Transformer using Shifted Windows | Liu et al. | 2021 | ICCV | [Link](https://arxiv.org/abs/2103.14030) | SOTA ImageNet accuracy; applicable to satellite imagery classification | Core: Swin image |
| Tropical cyclone intensity estimation using a deep convolutional neural network | Chen et al. | 2019 | Atmosphere | [Link](https://doi.org/10.3390/atmos10090484) | CNN on IR satellite achieves RMSE 9kt for TC intensity | Cyclone detection |
| Machine learning for flood inundation mapping using remote sensing imagery | Sarker et al. | 2019 | Journal of Hydrology | [Link](https://doi.org/10.1016/j.jhydrol.2019.05.034) | RF + SVM on Sentinel-1 SAR achieves 92% flood mapping accuracy | Flood detection |
| Earthquake magnitude prediction using multi-layer neural networks | Asim et al. | 2018 | PLOS ONE | [Link](https://doi.org/10.1371/journal.pone.0187389) | MLNN predicts M within ±0.5 using seismic catalog features | Earthquake ML |
| Deep neural networks for automated wildfire detection | Zhang et al. | 2022 | Remote Sensing | [Link](https://doi.org/10.3390/rs14040903) | ResNet50 on MODIS/VIIRS achieves 96% fire detection F1 | Wildfire detection |
| Predicting Extreme Precipitation with Machine Learning | Chase et al. | 2022 | Geophysical Research Letters | [Link](https://arxiv.org/abs/2205.03300) | Random Forest with radar features improves extreme precip prediction | Flood risk |
| A Survey of Deep Learning for Weather and Climate Prediction | Salinas et al. | 2023 | ArXiv | [Link](https://arxiv.org/abs/2309.00379) | Comprehensive review: NWP, nowcasting, extreme events; identifies key gaps | Survey |
| BGE M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity | Chen et al. | 2024 | ArXiv | [Link](https://arxiv.org/abs/2309.07597) | BGE-large tops BEIR leaderboard; used for disaster news retrieval | Core: BGE |
| BART: Denoising Sequence-to-Sequence Pre-training for NLG | Lewis et al. | 2020 | ACL | [Link](https://arxiv.org/abs/1910.13461) | BART-large-CNN achieves ROUGE-1 44.16 on CNN/DM summarization | Core: BART |

---

## State-of-the-Art Models

| Model | Task | Benchmark | Score | Date Verified | HuggingFace ID |
|-------|------|-----------|-------|---------------|----------------|
| Chronos-T5-Large | Probabilistic time-series forecasting | M4 MAE | SOTA zero-shot | 2024-03 | `amazon/chronos-t5-large` |
| Swin-Transformer-Base | Image classification (satellite proxy) | ImageNet Top-1 | 83.5% | 2023-01 | `microsoft/swin-base-patch4-window7-224` |
| BGE-large-en-v1.5 | Text embedding / semantic search | BEIR | 54.29 nDCG@10 | 2024-01 | `BAAI/bge-large-en-v1.5` |
| BGE-reranker-large | Cross-encoder reranking | BEIR reranking | 60.1 nDCG@10 | 2024-01 | `BAAI/bge-reranker-large` |
| BART-large-CNN | News summarization | CNN/DM ROUGE-1 | 44.16 | 2020-01 | `facebook/bart-large-cnn` |
| GraphCast (not on HF) | Medium-range NWP | ECMWF S2S skill | Outperforms IFS | 2023-11 | External (Google DeepMind) |
| Pangu-Weather (not on HF) | 1-hour to 7-day NWP | Z500 RMSE | < ECMWF IFS | 2023-07 | External (Huawei) |

---

## LLM Prompt Patterns

### FORECAST_NARRATIVE_PROMPT (in use)
**Purpose:** Translate sensor data + ML outputs into plain-language public forecast  
**Key parameters:** location, current conditions (7 fields), 7-day table, hazard alerts, news summary  
**Output format:** JSON with 7 keys: headline, current_conditions, 7_day_outlook, hazard_summary, public_advisory, confidence, key_message  
**Token budget:** ~1500 output tokens  
**Few-shot principle:** Include actual values in prompt to prevent hallucination of numbers

### PREPAREDNESS_CHECKLIST_PROMPT (in use)
**Purpose:** Generate event-specific emergency preparedness checklists  
**Input:** list of active alerts (hazard_type, level, headline, action_required)  
**Output format:** JSON with 6 keys: priority_actions, preparation_steps, supplies_checklist, evacuation_guidance, communication_plan, post_event_safety

### SITUATION_REPORT_PROMPT (in use)
**Purpose:** Emergency manager SITREP — only triggered when max_alert_level ≥ WARNING  
**Input:** alert_count, max_level, alert details, forecast summary, recent news  
**Output format:** JSON with 6 keys: situation_overview, threat_assessment, impact_forecast, response_priorities, resource_recommendations, confidence_assessment

### RESEARCH_SYNTHESIS_PROMPT (knowledge_updater)
**Purpose:** Summarize top-N crawled papers into improvement action items  
**Input:** list of {title, abstract, key_finding} from top-scored papers  
**Output:** 3-5 bullet-point improvement proposals with arXiv citations

---

## Authoritative Data Sources

| Source | URL | Data Type | Update Frequency | Free |
|--------|-----|-----------|-----------------|------|
| OpenMeteo API | https://api.open-meteo.com/v1/forecast | Weather forecast + current | Hourly (1h resolution) | Yes |
| USGS Earthquake Feed | https://earthquake.usgs.gov/fdsnws/event/1/query | Seismic events GeoJSON | Real-time (1–5 min delay) | Yes |
| NASA FIRMS VIIRS | https://firms.modaps.eosdis.nasa.gov/api/ | Wildfire hotspots CSV | Every orbit (~12h) | Free key |
| GDACS RSS | https://www.gdacs.org/xml/rss.xml | Global disaster alerts | Near-real-time | Yes |
| ReliefWeb API | https://api.reliefweb.int/v1/reports | Humanitarian situation reports | Daily | Yes |
| NOAA NDBC | https://www.ndbc.noaa.gov/data/latest_obs/ | Buoy meteorological data | Hourly | Yes |
| Copernicus Open Access Hub | https://scihub.copernicus.eu/ | Sentinel-2 satellite imagery | ~5-day revisit per tile | Yes |
| ECMWF Open Data | https://data.ecmwf.int/forecasts/ | Global NWP gridded | 4× daily | Yes |

---

## Self-Update Protocol

```yaml
# tools/knowledge_updater.py configuration
sources:
  arxiv:
    categories: [cs.CV, eess.SP, physics.ao-ph, cs.LG, cs.AI]
    queries:
      - "deep learning weather forecasting"
      - "satellite image storm classification neural network"
      - "flood prediction LSTM transformer"
      - "earthquake early warning machine learning"
      - "wildfire detection remote sensing"
    max_results_per_query: 30

  semantic_scholar:
    queries:
      - "numerical weather prediction deep learning 2024"
      - "tropical cyclone intensity forecasting CNN"
      - "precipitation nowcasting neural network"
      - "earthquake magnitude prediction deep learning"
      - "forest fire detection satellite deep learning"
    max_results_per_query: 10

scoring:
  recency_weight: 0.6       # Papers from last 12 months score highest
  relevance_weight: 0.4     # Domain keyword match score
  recency_decay_years: 10   # Papers older than 10 years score near 0

deduplication:
  method: sha256_url_hash   # SHA256 hash of paper URL/DOI
  storage: knowledge_hashes table in SQLite

schedule:
  frequency: weekly
  day: sunday
  time: "02:00 local"
  max_new_papers_per_run: 10
```

---

## Knowledge Update Log

### 2026-06-11 — Initial Seed: 15 foundational papers added
Sources: Manual curation from top weather/disaster ML literature.
Papers added:
1. GraphCast (Lam et al. 2023) — deep learning NWP
2. Pangu-Weather (Bi et al. 2023) — Transformer NWP
3. FourCastNet (Pathak et al. 2022) — FNO weather emulator
4. Aurora foundation model (Bodnar et al. 2024)
5. Chronos-T5 (Ansari et al. 2024) — time-series forecasting
6. ConvLSTM nowcasting (Shi et al. 2017)
7. Swin Transformer (Liu et al. 2021) — image classification
8. TC intensity estimation CNN (Chen et al. 2019)
9. Flood inundation ML mapping (Sarker et al. 2019)
10. Earthquake ML prediction (Asim et al. 2018)
11. Wildfire DNN detection (Zhang et al. 2022)
12. Extreme precipitation ML (Chase et al. 2022)
13. Deep learning weather survey (Salinas et al. 2023)
14. BGE M3-Embedding (Chen et al. 2024)
15. BART summarization (Lewis et al. 2020)
Total: 15 papers. Next update: 2026-06-18 (automated).
