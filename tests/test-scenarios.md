# Test Scenarios — weather-disaster-agent

## Scenario 1 — Golden Path: Tropical Storm Landfall (Bangkok, Thailand)
**Input:** `lat=13.7563, lon=100.5018, radius_km=500, location_name="Bangkok, Thailand"`  
**Trigger:** Simulate typhoon conditions: wind_speed=35 m/s, pressure=975 hPa, precipitation=120 mm/day  
**Expected pipeline:**
1. OpenMeteo returns current conditions with typhoon-level wind and rain
2. `ForecastEngine` detects storm signature via `_heuristic_satellite` (cloud>90, wind>32, pressure<980)
3. `AlertManager` triggers: `strong_wind` EMERGENCY (wind≥32 m/s) + `heavy_rain` WARNING + `storm_surge` WARNING + `flash_flood` WARNING (SCS runoff>30mm)
4. `ReportGenerator` calls Claude → JSON with `hurricane-force winds: 35.0 m/s` headline
5. `preparedness_checklist` returned with `priority_actions` including evacuation guidance
6. Session persisted to SQLite
**Pass criteria:** `max_alert_level == EMERGENCY`, `life_safety_risk == true`, `report.headline` contains wind speed, checklist is non-empty

---

## Scenario 2 — Earthquake Alert + Tsunami Risk (Sumatra Coastline)
**Input:** `lat=3.5952, lon=98.6722, radius_km=300`  
**Trigger:** USGS returns M7.8 earthquake at depth 35km, 80km from query point, tsunami flag set  
**Expected:**
1. `DataCollector._collect_earthquakes` returns `EarthquakeData(magnitude=7.8, depth_km=35, tsunami_risk=True, distance_km=80)`
2. `AlertManager._check_earthquakes` → `level=EMERGENCY, level_int=5`
3. `headline` contains "M7.8" and "TSUNAMI WARNING"
4. `action_required` includes "DROP, COVER, HOLD ON" and tsunami coastal warning
5. `situation_report` generated (max_level≥4 triggers SITREP)
**Pass criteria:** `max_alert_level == EMERGENCY`, alert headline contains "M7.8", `tsunami_risk=True` in underlying data

---

## Scenario 3 — Wildfire Detection (California)
**Input:** `lat=36.7783, lon=-119.4179, radius_km=200`  
**Trigger:** NASA FIRMS returns 12 fire hotspots within 100km, closest at 30km with FRP=120MW, confidence=high  
**Expected:**
1. `DataCollector._collect_fires` parses VIIRS CSV data
2. `AlertManager._check_fires` → `level=WARNING` (high-confidence FRP≥50MW within 50km)
3. `headline` contains "Active wildfire" and distance
4. `action_required` includes evacuation monitoring and AQI check
5. Forecasted 7-day outlook notes smoke risk if wind direction brings it toward query point
**Pass criteria:** `wildfire` alert at WARNING level, fire_count≥12, `distance_km≤50` in closest high-FRP fire

---

## Scenario 4 — All Data Sources Unavailable (Graceful Degradation)
**Input:** `lat=51.5074, lon=-0.1278, radius_km=100` (London)  
**Trigger:** Mock all HTTP requests to raise `aiohttp.ClientConnectionError`  
**Expected:**
1. All 5 `asyncio.gather` tasks return exceptions
2. `collected.collection_errors` has 5 entries
3. `weather == None`, `earthquakes == []`, `fires == []`, `news_items == []`
4. `ForecastEngine.forecast` returns `ForecastResult` with `errors` list
5. `ReportGenerator._fallback_narrative` is called (LLM may also fail)
6. `report.confidence == "LOW"`  
7. Session still persisted to SQLite with error log
**Pass criteria:** No unhandled exceptions raised; `collection_errors` length≥3; `confidence == "LOW"`; session saved

---

## Scenario 5 — Flash Flood SCS-CN Detection (Bangladesh)
**Input:** `lat=23.6850, lon=90.3563, radius_km=200` (Dhaka)  
**Trigger:** OpenMeteo returns precipitation=80mm/day, hourly_precipitation with 3-hour peak of 45mm  
**Expected:**
1. `AlertManager._check_flash_flood` computes SCS CN=75 → S=84.7mm → runoff Q=((80-16.9)^2)/(80+67.7) ≈ 26.8mm  
2. Peak 3h = 45mm > threshold (25mm*1.5=37.5mm) → `WATCH` level triggered
3. `heavy_rain` WARNING also triggered (80mm ≥ 50mm threshold)
4. Two alerts active: `heavy_rain` WARNING + `flash_flood` WATCH
5. Preparedness checklist includes drainage monitoring and flood-proof valuables
**Pass criteria:** both `heavy_rain` and `flash_flood` in active_alerts; `flash_flood.level == "WATCH"` or `"WARNING"` depending on runoff value

---

## Scenario 6 — Knowledge Crawler Deduplication
**Input:** `python tools/knowledge_updater.py` (standalone run)  
**Trigger:** Run crawler twice in succession  
**Expected:**
1. First run: N papers fetched from ArXiv+S2, K unique (not in knowledge_hashes), K rows appended to SECOND-KNOWLEDGE-BRAIN.md
2. All K paper URLs recorded as SHA256 hashes in knowledge_hashes table
3. Second run: 0 new papers added (all already known)
4. SECOND-KNOWLEDGE-BRAIN.md knowledge update log shows two entries with correct counts
5. No duplicate rows appear in the markdown table
**Pass criteria:** `second_run["new_papers"] == 0`; knowledge_hashes table count equals first_run["total_known"]

---

## Scenario 7 — Extreme Heat + UV (Middle East)
**Input:** `lat=24.4539, lon=54.3773, radius_km=100` (Abu Dhabi)  
**Trigger:** OpenMeteo returns temperature_max=46°C, uv_index=13, wind_speed=5 m/s  
**Expected:**
1. `AlertManager._check_heat` → `temperature_max=46 ≥ extreme_heat+5=45` → `level=EMERGENCY`
2. Headline: "Life-threatening extreme heat: 46.0°C"
3. `action_required` includes "Seek air-conditioned shelter immediately"
4. UV alert advisory also generated (uv=13 ≥ 11 extreme threshold)
5. `ForecastEngine` reports `temperature_forecast.trend` based on hourly data
**Pass criteria:** `extreme_heat` alert at `EMERGENCY` level; life_safety_risk=true

---

## Scenario 8 — REST API Full Integration
**Input:** `POST /api/v1/forecast` with body `{"latitude": 35.6762, "longitude": 139.6503, "location_name": "Tokyo"}`  
**Expected sequence:**
1. API returns HTTP 200 with JSON body containing all required keys
2. `session_id` is 12-character hex string
3. `alerts.max_level` is a valid level string
4. `report.raw_markdown` is non-empty string starting with "# Weather"
5. `GET /api/v1/forecast/markdown?lat=35.6762&lon=139.6503` returns Content-Type: text/markdown
6. `GET /api/v1/sessions?limit=1` returns the just-created session
7. `GET /health` returns `{"status": "ok"}`
8. `GET /metrics` returns Prometheus-format text with `weather_agent_sessions_total`
**Pass criteria:** All 8 HTTP requests return expected status codes and content types
