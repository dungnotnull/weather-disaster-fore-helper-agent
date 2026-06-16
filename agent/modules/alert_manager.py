"""
Multi-hazard alert manager.
Evaluates collected data against configurable thresholds and emits structured alerts.
Implements SCS Curve Number method for flash-flood risk estimation.
Alert levels: INFO(1) → ADVISORY(2) → WATCH(3) → WARNING(4) → EMERGENCY(5)
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

ALERT_LEVELS = {
    "INFO": 1,
    "ADVISORY": 2,
    "WATCH": 3,
    "WARNING": 4,
    "EMERGENCY": 5,
}

ALERT_LEVEL_NAMES = {v: k for k, v in ALERT_LEVELS.items()}

HAZARD_TYPES = [
    "extreme_heat",
    "extreme_cold",
    "heavy_rain",
    "strong_wind",
    "storm_surge",
    "flash_flood",
    "earthquake",
    "wildfire",
]


@dataclass
class HazardAlert:
    hazard_type: str
    level: str               # INFO / ADVISORY / WATCH / WARNING / EMERGENCY
    level_int: int           # 1–5
    headline: str
    description: str
    affected_area: str       # lat/lon description
    triggered_value: float   # the measurement that triggered this
    threshold_value: float   # the threshold that was crossed
    unit: str
    timestamp: datetime
    action_required: str
    source_data: str         # which data source triggered this


@dataclass
class AlertSummary:
    latitude: float
    longitude: float
    evaluation_time: datetime
    max_alert_level: str
    max_alert_level_int: int
    active_alerts: list = field(default_factory=list)   # list[HazardAlert]
    all_clear: bool = True
    life_safety_risk: bool = False
    recommended_actions: list = field(default_factory=list)


class AlertManager:
    """
    Evaluates WeatherData, EarthquakeData, FireData, and ForecastResult against
    configurable thresholds and returns an AlertSummary with all triggered alerts.
    """

    def __init__(self, config: dict):
        self.cfg = config.get("alert_thresholds", {})
        self.default_cfg = {
            "extreme_heat_celsius": 40.0,
            "extreme_cold_celsius": -20.0,
            "heavy_rain_mm_day": 50.0,
            "very_heavy_rain_mm_day": 100.0,
            "extreme_rain_mm_day": 150.0,
            "strong_wind_ms": 20.0,
            "very_strong_wind_ms": 28.0,
            "hurricane_wind_ms": 32.0,
            "storm_surge_wind_threshold_ms": 25.0,
            "earthquake_watch_magnitude": 5.0,
            "earthquake_warning_magnitude": 6.0,
            "earthquake_emergency_magnitude": 7.0,
            "earthquake_depth_tsunami_km": 70.0,
            "fire_frp_threshold_mw": 50.0,
            "fire_density_per_100km2": 5,
            "flash_flood_scs_cn_threshold": 70.0,
            "flash_flood_rain_mm_hour": 25.0,
            "uv_extreme_index": 11,
            "visibility_low_km": 1.0,
        }

    def _t(self, key: str) -> float:
        return float(self.cfg.get(key, self.default_cfg.get(key, 0)))

    def evaluate(
        self,
        latitude: float,
        longitude: float,
        weather_data,
        earthquakes: list,
        fires: list,
        forecast_result=None,
    ) -> AlertSummary:
        """Evaluate all hazards and return AlertSummary."""
        alerts = []
        area = f"({latitude:.4f}, {longitude:.4f})"

        if weather_data:
            alerts.extend(self._check_heat(weather_data, area))
            alerts.extend(self._check_cold(weather_data, area))
            alerts.extend(self._check_rain(weather_data, area))
            alerts.extend(self._check_wind(weather_data, area))
            alerts.extend(self._check_flash_flood(weather_data, area))

        if earthquakes:
            alerts.extend(self._check_earthquakes(earthquakes, area))

        if fires:
            alerts.extend(self._check_fires(fires, latitude, longitude, area))

        if forecast_result and forecast_result.satellite_analysis:
            alerts.extend(self._check_satellite(forecast_result.satellite_analysis, area))

        # Deduplicate by hazard type, keep highest level per type
        alerts = self._deduplicate(alerts)

        max_level = max((a.level_int for a in alerts), default=0)
        now = datetime.now(timezone.utc)

        summary = AlertSummary(
            latitude=latitude,
            longitude=longitude,
            evaluation_time=now,
            max_alert_level=ALERT_LEVEL_NAMES.get(max_level, "NONE") if max_level > 0 else "NONE",
            max_alert_level_int=max_level,
            active_alerts=alerts,
            all_clear=len(alerts) == 0,
            life_safety_risk=max_level >= 4,
            recommended_actions=self._build_recommended_actions(alerts),
        )
        return summary

    # ------------------------------------------------------------------
    # Heat
    # ------------------------------------------------------------------
    def _check_heat(self, w, area: str) -> list:
        alerts = []
        temp_max = w.temperature_max or w.temperature_current or 0.0
        heat = self._t("extreme_heat_celsius")
        uv_extreme = self._t("uv_extreme_index")

        if temp_max >= heat + 5:
            alerts.append(HazardAlert(
                hazard_type="extreme_heat",
                level="EMERGENCY",
                level_int=5,
                headline=f"Life-threatening extreme heat: {temp_max:.1f}°C",
                description=f"Maximum temperature {temp_max:.1f}°C exceeds extreme danger threshold of {heat + 5:.1f}°C. Outdoor activity life-threatening.",
                affected_area=area,
                triggered_value=temp_max,
                threshold_value=heat + 5,
                unit="°C",
                timestamp=datetime.now(timezone.utc),
                action_required="Seek air-conditioned shelter immediately. Do not go outdoors between 10:00–18:00.",
                source_data="OpenMeteo",
            ))
        elif temp_max >= heat:
            alerts.append(HazardAlert(
                hazard_type="extreme_heat",
                level="WARNING",
                level_int=4,
                headline=f"Extreme heat warning: {temp_max:.1f}°C",
                description=f"Maximum temperature {temp_max:.1f}°C exceeds extreme heat threshold of {heat:.1f}°C.",
                affected_area=area,
                triggered_value=temp_max,
                threshold_value=heat,
                unit="°C",
                timestamp=datetime.now(timezone.utc),
                action_required="Limit outdoor activity. Stay hydrated. Check on elderly and vulnerable.",
                source_data="OpenMeteo",
            ))
        elif temp_max >= heat - 5 and (w.uv_index or 0) >= uv_extreme:
            alerts.append(HazardAlert(
                hazard_type="extreme_heat",
                level="ADVISORY",
                level_int=2,
                headline=f"Heat advisory + extreme UV index {w.uv_index:.0f}",
                description=f"Temperature {temp_max:.1f}°C and UV index {w.uv_index:.0f} (extreme) together pose heat stress risk.",
                affected_area=area,
                triggered_value=temp_max,
                threshold_value=heat - 5,
                unit="°C",
                timestamp=datetime.now(timezone.utc),
                action_required="Wear sunscreen SPF 50+. Stay hydrated. Limit prolonged outdoor exposure.",
                source_data="OpenMeteo",
            ))
        return alerts

    # ------------------------------------------------------------------
    # Cold
    # ------------------------------------------------------------------
    def _check_cold(self, w, area: str) -> list:
        alerts = []
        temp_min = w.temperature_min or w.temperature_current or 0.0
        cold = self._t("extreme_cold_celsius")

        if temp_min <= cold - 10:
            alerts.append(HazardAlert(
                hazard_type="extreme_cold",
                level="EMERGENCY",
                level_int=5,
                headline=f"Dangerous extreme cold: {temp_min:.1f}°C",
                description=f"Minimum temperature {temp_min:.1f}°C. Frostbite possible within minutes. Life-threatening for outdoor exposure.",
                affected_area=area,
                triggered_value=temp_min,
                threshold_value=cold - 10,
                unit="°C",
                timestamp=datetime.now(timezone.utc),
                action_required="AVOID ALL OUTDOOR EXPOSURE. Emergency warming centers active.",
                source_data="OpenMeteo",
            ))
        elif temp_min <= cold:
            alerts.append(HazardAlert(
                hazard_type="extreme_cold",
                level="WARNING",
                level_int=4,
                headline=f"Extreme cold warning: {temp_min:.1f}°C",
                description=f"Minimum temperature {temp_min:.1f}°C exceeds extreme cold threshold.",
                affected_area=area,
                triggered_value=temp_min,
                threshold_value=cold,
                unit="°C",
                timestamp=datetime.now(timezone.utc),
                action_required="Cover exposed skin. Wear layered clothing. Check on isolated individuals.",
                source_data="OpenMeteo",
            ))
        return alerts

    # ------------------------------------------------------------------
    # Rain
    # ------------------------------------------------------------------
    def _check_rain(self, w, area: str) -> list:
        alerts = []
        precip = w.precipitation or 0.0
        heavy = self._t("heavy_rain_mm_day")
        very_heavy = self._t("very_heavy_rain_mm_day")
        extreme = self._t("extreme_rain_mm_day")

        if precip >= extreme:
            alerts.append(HazardAlert(
                hazard_type="heavy_rain",
                level="EMERGENCY",
                level_int=5,
                headline=f"Extreme rainfall: {precip:.1f}mm",
                description=f"Extreme precipitation {precip:.1f}mm/day exceeds {extreme:.0f}mm extreme threshold. Catastrophic flooding likely.",
                affected_area=area,
                triggered_value=precip,
                threshold_value=extreme,
                unit="mm/day",
                timestamp=datetime.now(timezone.utc),
                action_required="EVACUATE flood-prone areas immediately. Do not cross flooded roads.",
                source_data="OpenMeteo",
            ))
        elif precip >= very_heavy:
            alerts.append(HazardAlert(
                hazard_type="heavy_rain",
                level="WARNING",
                level_int=4,
                headline=f"Very heavy rainfall: {precip:.1f}mm",
                description=f"Very heavy precipitation {precip:.1f}mm/day. Significant flooding expected in low-lying areas.",
                affected_area=area,
                triggered_value=precip,
                threshold_value=very_heavy,
                unit="mm/day",
                timestamp=datetime.now(timezone.utc),
                action_required="Avoid low-lying areas and waterways. Prepare emergency kit.",
                source_data="OpenMeteo",
            ))
        elif precip >= heavy:
            alerts.append(HazardAlert(
                hazard_type="heavy_rain",
                level="WATCH",
                level_int=3,
                headline=f"Heavy rainfall watch: {precip:.1f}mm",
                description=f"Heavy precipitation {precip:.1f}mm/day. Possible localised flooding.",
                affected_area=area,
                triggered_value=precip,
                threshold_value=heavy,
                unit="mm/day",
                timestamp=datetime.now(timezone.utc),
                action_required="Monitor weather updates. Keep drains clear. Move valuables above floor level.",
                source_data="OpenMeteo",
            ))
        return alerts

    # ------------------------------------------------------------------
    # Wind / Storm surge
    # ------------------------------------------------------------------
    def _check_wind(self, w, area: str) -> list:
        alerts = []
        wind = w.wind_speed or 0.0
        strong = self._t("strong_wind_ms")
        very_strong = self._t("very_strong_wind_ms")
        hurricane = self._t("hurricane_wind_ms")
        surge_threshold = self._t("storm_surge_wind_threshold_ms")

        if wind >= hurricane:
            alerts.append(HazardAlert(
                hazard_type="strong_wind",
                level="EMERGENCY",
                level_int=5,
                headline=f"Hurricane-force winds: {wind:.1f}m/s ({wind * 3.6:.0f}km/h)",
                description=f"Hurricane-force winds {wind:.1f}m/s (≥{hurricane}m/s threshold). Widespread destruction imminent.",
                affected_area=area,
                triggered_value=wind,
                threshold_value=hurricane,
                unit="m/s",
                timestamp=datetime.now(timezone.utc),
                action_required="SEEK STURDY SHELTER IMMEDIATELY. Do not drive. Brace for loss of utilities.",
                source_data="OpenMeteo",
            ))
        elif wind >= very_strong:
            alerts.append(HazardAlert(
                hazard_type="strong_wind",
                level="WARNING",
                level_int=4,
                headline=f"Storm-force winds: {wind:.1f}m/s ({wind * 3.6:.0f}km/h)",
                description=f"Storm-force winds {wind:.1f}m/s. Structural damage and flying debris risk.",
                affected_area=area,
                triggered_value=wind,
                threshold_value=very_strong,
                unit="m/s",
                timestamp=datetime.now(timezone.utc),
                action_required="Stay indoors. Secure loose outdoor objects. Avoid tall trees and structures.",
                source_data="OpenMeteo",
            ))
        elif wind >= strong:
            alerts.append(HazardAlert(
                hazard_type="strong_wind",
                level="WATCH",
                level_int=3,
                headline=f"Gale-force wind watch: {wind:.1f}m/s ({wind * 3.6:.0f}km/h)",
                description=f"Gale-force winds {wind:.1f}m/s. Difficult driving conditions. Tree fall risk.",
                affected_area=area,
                triggered_value=wind,
                threshold_value=strong,
                unit="m/s",
                timestamp=datetime.now(timezone.utc),
                action_required="Secure outdoor furniture. Caution when driving. Power outages possible.",
                source_data="OpenMeteo",
            ))

        # Storm surge (coastal only — heuristic: if strong wind + low pressure)
        if wind >= surge_threshold and (w.pressure or 1013) < 990:
            alerts.append(HazardAlert(
                hazard_type="storm_surge",
                level="WARNING",
                level_int=4,
                headline=f"Storm surge risk: {wind:.1f}m/s wind + pressure {w.pressure:.1f}hPa",
                description="Combination of strong onshore winds and low atmospheric pressure may drive abnormal coastal flooding.",
                affected_area=area,
                triggered_value=wind,
                threshold_value=surge_threshold,
                unit="m/s",
                timestamp=datetime.now(timezone.utc),
                action_required="Coastal communities: move to higher ground. Monitor official tide alerts.",
                source_data="OpenMeteo",
            ))
        return alerts

    # ------------------------------------------------------------------
    # Flash flood (SCS Curve Number)
    # ------------------------------------------------------------------
    def _check_flash_flood(self, w, area: str) -> list:
        """
        Simplified SCS-CN flash flood risk estimation.
        CN=75 assumed (suburban mixed terrain) if unknown.
        S = (25400/CN) - 254  (S in mm)
        Runoff Q = (P - 0.2*S)^2 / (P + 0.8*S) when P > 0.2*S
        """
        alerts = []
        precip = w.precipitation or 0.0
        hourly_precip = w.hourly_precipitation or []
        cn = self._t("flash_flood_scs_cn_threshold")  # 70 default (open land, wet)
        cn = max(30.0, min(98.0, cn))
        S = (25400.0 / cn) - 254.0  # mm
        ia = 0.2 * S  # initial abstraction

        runoff = 0.0
        if precip > ia:
            runoff = ((precip - ia) ** 2) / (precip + 0.8 * S)

        # Peak 3-hour rainfall from hourly data
        peak_3h = 0.0
        if hourly_precip:
            for i in range(len(hourly_precip) - 2):
                window = sum(h for h in hourly_precip[i:i+3] if h is not None)
                peak_3h = max(peak_3h, window)

        flash_threshold_mm_h = self._t("flash_flood_rain_mm_hour")

        if runoff > 30 or peak_3h > flash_threshold_mm_h * 3:
            alerts.append(HazardAlert(
                hazard_type="flash_flood",
                level="WARNING",
                level_int=4,
                headline=f"Flash flood warning: SCS runoff {runoff:.1f}mm, 3h peak {peak_3h:.1f}mm",
                description=f"SCS Curve Number analysis (CN={cn:.0f}) estimates {runoff:.1f}mm surface runoff. Flash flooding likely in low-lying areas and waterways.",
                affected_area=area,
                triggered_value=runoff,
                threshold_value=30.0,
                unit="mm runoff",
                timestamp=datetime.now(timezone.utc),
                action_required="Move away from streams and drainage channels immediately. Do not attempt to ford flooded roads.",
                source_data="OpenMeteo+SCS-CN",
            ))
        elif runoff > 15 or peak_3h > flash_threshold_mm_h * 1.5:
            alerts.append(HazardAlert(
                hazard_type="flash_flood",
                level="WATCH",
                level_int=3,
                headline=f"Flash flood watch: SCS runoff {runoff:.1f}mm",
                description=f"SCS analysis estimates {runoff:.1f}mm surface runoff. Flash flooding possible in susceptible areas.",
                affected_area=area,
                triggered_value=runoff,
                threshold_value=15.0,
                unit="mm runoff",
                timestamp=datetime.now(timezone.utc),
                action_required="Avoid flood-prone areas. Monitor local waterways. Prepare emergency kit.",
                source_data="OpenMeteo+SCS-CN",
            ))
        return alerts

    # ------------------------------------------------------------------
    # Earthquakes
    # ------------------------------------------------------------------
    def _check_earthquakes(self, earthquakes: list, area: str) -> list:
        alerts = []
        m_watch = self._t("earthquake_watch_magnitude")
        m_warn = self._t("earthquake_warning_magnitude")
        m_emerg = self._t("earthquake_emergency_magnitude")

        # Take the largest magnitude earthquake within 250km
        nearby = [eq for eq in earthquakes if eq.distance_km <= 250]
        if not nearby:
            return alerts
        biggest = max(nearby, key=lambda e: e.magnitude)
        mag = biggest.magnitude
        dist = biggest.distance_km

        if mag >= m_emerg:
            level, level_int = "EMERGENCY", 5
            action = "DROP, COVER, HOLD ON. After shaking stops: evacuate damaged buildings. Tsunami alert if coastal."
        elif mag >= m_warn:
            level, level_int = "WARNING", 4
            action = "Stay away from damaged buildings. Aftershock risk. Check gas/water lines."
        elif mag >= m_watch:
            level, level_int = "WATCH", 3
            action = "Inspect your building for damage. Be alert for aftershocks."
        else:
            return alerts

        tsunami_note = " TSUNAMI WARNING ISSUED." if biggest.tsunami_risk else ""
        alerts.append(HazardAlert(
            hazard_type="earthquake",
            level=level,
            level_int=level_int,
            headline=f"M{mag:.1f} earthquake {dist:.0f}km away — {biggest.location_description}{tsunami_note}",
            description=(
                f"Magnitude {mag:.1f} earthquake at depth {biggest.depth_km:.0f}km, "
                f"{dist:.0f}km from your location. {biggest.location_description}."
                f"{' TSUNAMI RISK DETECTED.' if biggest.tsunami_risk else ''}"
            ),
            affected_area=area,
            triggered_value=mag,
            threshold_value=m_watch,
            unit="Richter magnitude",
            timestamp=biggest.timestamp,
            action_required=action,
            source_data="USGS",
        ))
        return alerts

    # ------------------------------------------------------------------
    # Wildfires
    # ------------------------------------------------------------------
    def _check_fires(self, fires: list, lat: float, lon: float, area: str) -> list:
        alerts = []
        frp_threshold = self._t("fire_frp_threshold_mw")
        density_threshold = self._t("fire_density_per_100km2")

        nearby_50 = [f for f in fires if f.distance_km <= 50]
        nearby_100 = [f for f in fires if f.distance_km <= 100]
        high_frp = [f for f in nearby_50 if f.frp >= frp_threshold and f.confidence == "high"]

        if high_frp:
            closest = min(high_frp, key=lambda f: f.distance_km)
            alerts.append(HazardAlert(
                hazard_type="wildfire",
                level="WARNING",
                level_int=4,
                headline=f"Active wildfire {closest.distance_km:.0f}km away (FRP {closest.frp:.0f}MW)",
                description=(
                    f"NASA FIRMS detects high-confidence wildfire with fire radiative power "
                    f"{closest.frp:.0f}MW at {closest.distance_km:.0f}km from your location."
                ),
                affected_area=area,
                triggered_value=closest.frp,
                threshold_value=frp_threshold,
                unit="MW FRP",
                timestamp=closest.acquisition_date,
                action_required="Monitor evacuation orders. Prepare go-bag. Check air quality (AQI).",
                source_data="NASA_FIRMS",
            ))
        elif len(nearby_100) >= density_threshold:
            alerts.append(HazardAlert(
                hazard_type="wildfire",
                level="WATCH",
                level_int=3,
                headline=f"Multiple wildfire detections: {len(nearby_100)} hotspots within 100km",
                description=f"NASA FIRMS detects {len(nearby_100)} fire hotspots within 100km. Wind direction may shift smoke toward your location.",
                affected_area=area,
                triggered_value=len(nearby_100),
                threshold_value=density_threshold,
                unit="hotspot count",
                timestamp=datetime.now(timezone.utc),
                action_required="Monitor air quality. Be ready to evacuate if fire spreads toward your area.",
                source_data="NASA_FIRMS",
            ))
        return alerts

    # ------------------------------------------------------------------
    # Satellite cyclone detection
    # ------------------------------------------------------------------
    def _check_satellite(self, sat_analysis, area: str) -> list:
        alerts = []
        if sat_analysis.cyclone_detected and sat_analysis.cyclone_confidence >= 0.6:
            alerts.append(HazardAlert(
                hazard_type="strong_wind",
                level="WATCH",
                level_int=3,
                headline=f"Cyclonic pattern detected via satellite (confidence {sat_analysis.cyclone_confidence:.0%})",
                description=f"Satellite imagery analysis indicates a potential tropical cyclone / hurricane signature. {sat_analysis.analysis_notes}",
                affected_area=area,
                triggered_value=sat_analysis.cyclone_confidence,
                threshold_value=0.6,
                unit="probability",
                timestamp=datetime.now(timezone.utc),
                action_required="Monitor official NHC/JMA/IMD bulletins. Prepare for rapid escalation of alerts.",
                source_data="Satellite",
            ))
        return alerts

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _deduplicate(self, alerts: list) -> list:
        """Keep highest-level alert per hazard type."""
        best: dict = {}
        for alert in alerts:
            h = alert.hazard_type
            if h not in best or alert.level_int > best[h].level_int:
                best[h] = alert
        return sorted(best.values(), key=lambda a: a.level_int, reverse=True)

    def _build_recommended_actions(self, alerts: list) -> list:
        seen = set()
        actions = []
        for alert in sorted(alerts, key=lambda a: a.level_int, reverse=True):
            if alert.action_required and alert.action_required not in seen:
                actions.append(f"[{alert.level}] {alert.hazard_type.upper()}: {alert.action_required}")
                seen.add(alert.action_required)
        return actions
