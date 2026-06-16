"""
Forecast engine using Chronos-T5-Large for time-series and Swin-Transformer for satellite imagery.
Falls back to statistical heuristics when HuggingFace models are unavailable.
"""
import logging
import statistics
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from tools.hf_model_manager import HFModelManager

logger = logging.getLogger(__name__)


@dataclass
class TimeSeriesForecast:
    metric: str                # temperature / precipitation / wind_speed
    current_value: float
    forecast_24h: float
    forecast_48h: float
    forecast_72h: float
    trend: str                 # rising / falling / stable
    confidence: float          # 0.0–1.0
    model_used: str            # chronos-t5 / statistical-heuristic


@dataclass
class SatelliteAnalysis:
    cloud_cover_pct: float
    storm_signature_detected: bool
    storm_confidence: float
    cyclone_detected: bool
    cyclone_confidence: float
    analysis_notes: str
    model_used: str            # swin-transformer / heuristic


@dataclass
class ForecastResult:
    temperature_forecast: Optional[TimeSeriesForecast] = None
    precipitation_forecast: Optional[TimeSeriesForecast] = None
    wind_forecast: Optional[TimeSeriesForecast] = None
    satellite_analysis: Optional[SatelliteAnalysis] = None
    forecast_summary: str = ""
    data_quality_score: float = 0.0   # 0.0–1.0 based on hours of input data
    errors: list = field(default_factory=list)


def _linear_trend(values: list) -> tuple:
    """Return (slope, next_val, trend_label) for a list of numeric values."""
    n = len(values)
    if n < 2:
        return 0.0, values[0] if values else 0.0, "stable"
    xs = list(range(n))
    mean_x = sum(xs) / n
    mean_y = sum(values) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, values))
    den = sum((x - mean_x) ** 2 for x in xs) or 1e-9
    slope = num / den
    next_val = mean_y + slope * n
    if slope > 0.1:
        trend = "rising"
    elif slope < -0.1:
        trend = "falling"
    else:
        trend = "stable"
    return slope, next_val, trend


def _extrapolate(values: list, steps: int) -> float:
    """Simple linear extrapolation."""
    if not values:
        return 0.0
    if len(values) < 2:
        return values[0]
    slope, _, _ = _linear_trend(values)
    return values[-1] + slope * steps


class ForecastEngine:
    """
    Probabilistic time-series forecasting using Chronos-T5-Large (primary)
    and Swin-Transformer for satellite cloud/storm classification (primary).
    Heuristic fallback for both when HuggingFace models are unavailable.
    """

    def __init__(self, config: dict, hf_manager: Optional["HFModelManager"] = None):
        self.config = config
        self.hf = hf_manager

    async def forecast(self, weather_data, satellite_image_path: Optional[str] = None) -> ForecastResult:
        """Run full forecast pipeline from collected weather data."""
        result = ForecastResult()

        if weather_data is None:
            result.errors.append("No weather data available — forecast skipped.")
            return result

        hourly_temp = [v for v in (weather_data.hourly_temperature or []) if v is not None]
        hourly_precip = [v for v in (weather_data.hourly_precipitation or []) if v is not None]
        hourly_wind = [v for v in (weather_data.hourly_wind_speed or []) if v is not None]

        # Data quality: fraction of expected 48 hours present
        n_hours = max(len(hourly_temp), len(hourly_precip), len(hourly_wind), 1)
        result.data_quality_score = min(n_hours / 48.0, 1.0)

        # Time-series forecasting
        result.temperature_forecast = await self._forecast_series(
            hourly_temp, "temperature", weather_data.temperature_current
        )
        result.precipitation_forecast = await self._forecast_series(
            hourly_precip, "precipitation", weather_data.precipitation
        )
        result.wind_forecast = await self._forecast_series(
            hourly_wind, "wind_speed", weather_data.wind_speed
        )

        # Satellite analysis
        if satellite_image_path and self.config.get("satellite_analysis_enabled", True):
            result.satellite_analysis = await self._analyze_satellite(satellite_image_path, weather_data)
        else:
            result.satellite_analysis = self._heuristic_satellite(weather_data)

        result.forecast_summary = self._build_summary(result, weather_data)
        return result

    async def _forecast_series(self, values: list, metric: str, current: float) -> TimeSeriesForecast:
        """Use Chronos-T5 if available, else statistical heuristic."""
        if not values:
            values = [current] * 4

        # Try Chronos-T5
        if self.hf is not None:
            try:
                forecast_vals = self.hf.forecast_timeseries(values, horizon=3)
                if forecast_vals and len(forecast_vals) >= 3:
                    _, _, trend = _linear_trend(values[-12:] if len(values) >= 12 else values)
                    return TimeSeriesForecast(
                        metric=metric,
                        current_value=current,
                        forecast_24h=float(forecast_vals[0]),
                        forecast_48h=float(forecast_vals[1]),
                        forecast_72h=float(forecast_vals[2]),
                        trend=trend,
                        confidence=0.80,
                        model_used="chronos-t5-large",
                    )
            except Exception as exc:
                logger.warning("Chronos-T5 forecast failed for %s: %s", metric, exc)

        # Heuristic fallback: linear extrapolation + EMA smoothing
        recent = values[-24:] if len(values) >= 24 else values
        slope, _, trend = _linear_trend(recent)
        f24 = _extrapolate(recent, 24)
        f48 = _extrapolate(recent, 48)
        f72 = _extrapolate(recent, 72)

        # Clip precipitation to non-negative
        if metric == "precipitation":
            f24 = max(0.0, f24)
            f48 = max(0.0, f48)
            f72 = max(0.0, f72)

        return TimeSeriesForecast(
            metric=metric,
            current_value=current,
            forecast_24h=round(f24, 2),
            forecast_48h=round(f48, 2),
            forecast_72h=round(f72, 2),
            trend=trend,
            confidence=0.55,
            model_used="statistical-heuristic",
        )

    async def _analyze_satellite(self, image_path: str, weather_data) -> SatelliteAnalysis:
        """Use Swin-Transformer to classify satellite cloud/storm patterns."""
        if self.hf is not None:
            try:
                label, score = self.hf.classify_image(image_path)
                storm_detected = "storm" in label.lower() or "cyclone" in label.lower() or "thunder" in label.lower()
                cyclone_detected = "cyclone" in label.lower() or "hurricane" in label.lower() or "typhoon" in label.lower()
                return SatelliteAnalysis(
                    cloud_cover_pct=weather_data.cloud_cover,
                    storm_signature_detected=storm_detected,
                    storm_confidence=score if storm_detected else 0.0,
                    cyclone_detected=cyclone_detected,
                    cyclone_confidence=score if cyclone_detected else 0.0,
                    analysis_notes=f"Swin-Transformer label: {label} (confidence {score:.2f})",
                    model_used="swin-transformer",
                )
            except Exception as exc:
                logger.warning("Swin-Transformer analysis failed: %s", exc)

        return self._heuristic_satellite(weather_data)

    def _heuristic_satellite(self, weather_data) -> SatelliteAnalysis:
        """Rule-based satellite analysis from weather data when image unavailable."""
        cloud = weather_data.cloud_cover if weather_data else 0.0
        wind = weather_data.wind_speed if weather_data else 0.0
        precip = weather_data.precipitation if weather_data else 0.0
        pressure = weather_data.pressure if weather_data else 1013.0

        # Storm signature: high cloud cover + strong wind + low pressure
        storm_score = 0.0
        if cloud > 70:
            storm_score += 0.3
        if wind > 15:
            storm_score += 0.3
        if pressure < 995:
            storm_score += 0.2
        if precip > 20:
            storm_score += 0.2

        cyclone_score = 0.0
        if wind > 32 and pressure < 980:
            cyclone_score = 0.8
        elif wind > 25 and pressure < 990:
            cyclone_score = 0.4

        storm_detected = storm_score >= 0.5
        cyclone_detected = cyclone_score >= 0.6

        notes = (
            f"Heuristic: cloud={cloud:.0f}%, wind={wind:.1f}m/s, "
            f"pressure={pressure:.1f}hPa, precip={precip:.1f}mm"
        )
        return SatelliteAnalysis(
            cloud_cover_pct=cloud,
            storm_signature_detected=storm_detected,
            storm_confidence=storm_score,
            cyclone_detected=cyclone_detected,
            cyclone_confidence=cyclone_score,
            analysis_notes=notes,
            model_used="heuristic",
        )

    def _build_summary(self, result: ForecastResult, weather_data) -> str:
        parts = []
        if result.temperature_forecast:
            tf = result.temperature_forecast
            parts.append(
                f"Temperature: {tf.current_value:.1f}°C now → {tf.forecast_24h:.1f}°C (+24h), "
                f"{tf.forecast_48h:.1f}°C (+48h). Trend: {tf.trend}."
            )
        if result.precipitation_forecast:
            pf = result.precipitation_forecast
            parts.append(
                f"Precipitation: {pf.current_value:.1f}mm/day, "
                f"forecast {pf.forecast_24h:.1f}mm (+24h). Trend: {pf.trend}."
            )
        if result.wind_forecast:
            wf = result.wind_forecast
            parts.append(
                f"Wind: {wf.current_value:.1f}m/s, forecast {wf.forecast_24h:.1f}m/s (+24h). Trend: {wf.trend}."
            )
        if result.satellite_analysis:
            sa = result.satellite_analysis
            if sa.cyclone_detected:
                parts.append(f"CYCLONE SIGNATURE DETECTED (confidence {sa.cyclone_confidence:.0%}).")
            elif sa.storm_signature_detected:
                parts.append(f"Storm signature detected (confidence {sa.storm_confidence:.0%}).")
        return " ".join(parts) or "No forecast data available."
