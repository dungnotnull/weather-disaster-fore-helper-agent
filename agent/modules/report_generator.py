"""
LLM-powered public forecast narrative and disaster preparedness checklists.
Integrates weather data, alerts, forecasts, and news into a structured report.
"""
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from tools.llm_client import UnifiedLLMClient
    from tools.hf_model_manager import HFModelManager

logger = logging.getLogger(__name__)

FORECAST_NARRATIVE_PROMPT = """You are a professional meteorologist writing a public weather forecast bulletin.

Location: {location_desc} (lat={latitude:.4f}, lon={longitude:.4f})
Forecast Date: {date}

== Current Conditions ==
Temperature: {temp_current:.1f}Â°C (max {temp_max:.1f}Â°C, min {temp_min:.1f}Â°C)
Precipitation: {precipitation:.1f}mm/day
Wind: {wind_speed:.1f}m/s ({wind_kmh:.0f}km/h) from {wind_dir:.0f}Â°
Humidity: {humidity:.0f}%
Pressure: {pressure:.1f}hPa
Cloud cover: {cloud:.0f}%
UV Index: {uv:.1f}
Visibility: {visibility:.1f}km

== 7-Day Forecast ==
{forecast_table}

== Hazard Alerts ==
{alerts_text}

== Recent Disaster News ==
{news_summary}

== Forecast Model Summary ==
{model_summary}

Write a clear, professional public forecast bulletin in this exact JSON format:
{{
  "headline": "<one-sentence summary of the most significant weather condition>",
  "current_conditions": "<2â€“3 sentences describing current weather>",
  "7_day_outlook": "<3â€“4 sentences covering the forecast period>",
  "hazard_summary": "<describe any active hazards; say 'No significant hazards at this time' if none>",
  "public_advisory": "<plain-language advice for the general public based on conditions>",
  "confidence": "<HIGH|MEDIUM|LOW based on data availability>",
  "key_message": "<single most important message for the public in 1 sentence>"
}}
Respond ONLY with the JSON object. No markdown fences."""

PREPAREDNESS_CHECKLIST_PROMPT = """You are an emergency management specialist.
Given the following active hazard alerts for location ({latitude:.4f}, {longitude:.4f}):

{alerts_json}

Generate a comprehensive emergency preparedness checklist in JSON format:
{{
  "priority_actions": ["<immediate action 1>", "<immediate action 2>", ...],
  "preparation_steps": ["<step 1>", "<step 2>", ...],
  "supplies_checklist": ["<item 1>", "<item 2>", ...],
  "evacuation_guidance": "<evacuation advice or 'Evacuation not currently required' if no EMERGENCY alerts>",
  "communication_plan": "<how to stay informed and reach emergency services>",
  "post_event_safety": ["<safety check 1>", "<safety check 2>", ...]
}}
Respond ONLY with the JSON object. No markdown fences."""

SITUATION_REPORT_PROMPT = """You are an emergency manager writing a situation report (SITREP) for decision makers.

Location: {location_desc} (lat={latitude:.4f}, lon={longitude:.4f})
Report Time: {report_time}

Active Alerts: {alert_count} alerts, max level: {max_level}
Alert Details:
{alerts_text}

Forecast Summary:
{forecast_summary}

Recent News:
{news_text}

Write a concise SITREP in this exact JSON format:
{{
  "situation_overview": "<2â€“3 sentence executive summary>",
  "threat_assessment": "<current threat level and primary hazards>",
  "impact_forecast": "<expected impacts over next 24â€“72 hours>",
  "response_priorities": ["<priority 1>", "<priority 2>", "<priority 3>"],
  "resource_recommendations": ["<resource 1>", "<resource 2>"],
  "confidence_assessment": "<data quality and forecast confidence>"
}}
Respond ONLY with the JSON object. No markdown fences."""


@dataclass
class ForecastReport:
    latitude: float
    longitude: float
    generated_at: datetime
    headline: str
    current_conditions: str
    seven_day_outlook: str
    hazard_summary: str
    public_advisory: str
    confidence: str
    key_message: str
    preparedness_checklist: dict = field(default_factory=dict)
    situation_report: dict = field(default_factory=dict)
    alert_count: int = 0
    max_alert_level: str = "NONE"
    news_summary: str = ""
    model_used: str = "claude"
    raw_markdown: str = ""


def _format_forecast_table(forecast_days: list) -> str:
    if not forecast_days:
        return "No forecast data available."
    lines = ["| Date | Max°C | Min°C | Precip mm | Wind m/s | UV |"]
    lines.append("|------|-------|-------|-----------|----------|----|")
    for d in forecast_days:
        def _fmt_num(val):
            if val is None:
                return "N/A"
            try:
                return f"{float(val):.1f}"
            except (ValueError, TypeError):
                return "N/A"
        lines.append(
            f"| {d.get('date', 'N/A')} "
            f"| {_fmt_num(d.get('temp_max'))} "
            f"| {_fmt_num(d.get('temp_min'))} "
            f"| {_fmt_num(d.get('precipitation', 0.0))} "
            f"| {_fmt_num(d.get('wind_max', 0.0))} "
            f"| {_fmt_num(d.get('uv_index', 0.0))} |"
        )
    return "\n".join(lines)


def _format_alerts_text(alerts: list) -> str:
    if not alerts:
        return "No active hazard alerts."
    lines = []
    for a in alerts:
        lines.append(f"- [{a.level}] {a.hazard_type.upper()}: {a.headline}")
    return "\n".join(lines)


def _format_news_summary(news_items: list) -> str:
    if not news_items:
        return "No recent disaster news."
    recent = sorted(news_items, key=lambda n: n.published, reverse=True)[:5]
    return "\n".join(f"- {n.title} ({n.source}, {n.severity} severity)" for n in recent)


FALLBACK_REPORT = ForecastReport(
    latitude=0.0,
    longitude=0.0,
    generated_at=datetime.now(timezone.utc),
    headline="Weather data collected â€” LLM synthesis unavailable",
    current_conditions="Raw sensor data collected successfully. LLM narrative generation failed.",
    seven_day_outlook="Review the forecast_days field for raw 7-day data.",
    hazard_summary="Check active_alerts list for any triggered hazard thresholds.",
    public_advisory="Monitor official national meteorological service for your region.",
    confidence="LOW",
    key_message="Check official weather services for authoritative forecast.",
    model_used="fallback-template",
)


class ReportGenerator:
    """Generates LLM-powered forecast narratives, preparedness checklists, and SITREPs."""

    def __init__(self, config: dict, llm_client: Optional["UnifiedLLMClient"] = None, hf_manager: Optional["HFModelManager"] = None):
        self.config = config
        self.llm = llm_client
        self.hf = hf_manager

    async def generate(
        self,
        latitude: float,
        longitude: float,
        weather_data,
        forecast_result,
        alert_summary,
        news_items: list,
        location_name: str = "",
    ) -> ForecastReport:
        """Generate full forecast report."""
        now = datetime.now(timezone.utc)
        location_desc = location_name or f"lat={latitude:.4f}, lon={longitude:.4f}"

        # Build prompt context
        forecast_table = _format_forecast_table(
            weather_data.forecast_days if weather_data else []
        )
        alerts_text = _format_alerts_text(alert_summary.active_alerts if alert_summary else [])
        news_summary_text = _format_news_summary(news_items)
        model_summary = forecast_result.forecast_summary if forecast_result else "No forecast model output."

        narrative = None
        if self.llm and weather_data:
            prompt = FORECAST_NARRATIVE_PROMPT.format(
                location_desc=location_desc,
                latitude=latitude,
                longitude=longitude,
                date=now.strftime("%Y-%m-%d %H:%M UTC"),
                temp_current=weather_data.temperature_current or 0,
                temp_max=weather_data.temperature_max or 0,
                temp_min=weather_data.temperature_min or 0,
                precipitation=weather_data.precipitation or 0,
                wind_speed=weather_data.wind_speed or 0,
                wind_kmh=(weather_data.wind_speed or 0) * 3.6,
                wind_dir=weather_data.wind_direction or 0,
                humidity=weather_data.humidity or 0,
                pressure=weather_data.pressure or 1013,
                cloud=weather_data.cloud_cover or 0,
                uv=weather_data.uv_index or 0,
                visibility=weather_data.visibility or 10,
                forecast_table=forecast_table,
                alerts_text=alerts_text,
                news_summary=news_summary_text,
                model_summary=model_summary,
            )
            try:
                response_text = await self.llm.complete(prompt, max_tokens=1500)
                narrative = self._parse_json(response_text)
            except Exception as exc:
                logger.warning("LLM narrative generation failed: %s", exc)

        if not narrative:
            narrative = self._fallback_narrative(weather_data, alert_summary)

        # Preparedness checklist
        checklist = {}
        if alert_summary and alert_summary.active_alerts and self.llm:
            checklist = await self._generate_checklist(latitude, longitude, alert_summary)

        # SITREP (only for WARNING+ events)
        sitrep = {}
        if alert_summary and alert_summary.max_alert_level_int >= 4 and self.llm:
            sitrep = await self._generate_sitrep(latitude, longitude, alert_summary, forecast_result, news_items, location_desc, now)

        report = ForecastReport(
            latitude=latitude,
            longitude=longitude,
            generated_at=now,
            headline=narrative.get("headline", "Weather forecast generated"),
            current_conditions=narrative.get("current_conditions", ""),
            seven_day_outlook=narrative.get("7_day_outlook", ""),
            hazard_summary=narrative.get("hazard_summary", ""),
            public_advisory=narrative.get("public_advisory", ""),
            confidence=narrative.get("confidence", "MEDIUM"),
            key_message=narrative.get("key_message", ""),
            preparedness_checklist=checklist,
            situation_report=sitrep,
            alert_count=len(alert_summary.active_alerts) if alert_summary else 0,
            max_alert_level=alert_summary.max_alert_level if alert_summary else "NONE",
            news_summary=news_summary_text,
            model_used=self.llm.last_provider if self.llm and hasattr(self.llm, "last_provider") else "template",
        )
        report.raw_markdown = self._to_markdown(report, weather_data, alert_summary)
        return report

    async def _generate_checklist(self, lat: float, lon: float, alert_summary) -> dict:
        alerts_json = json.dumps(
            [{"hazard": a.hazard_type, "level": a.level, "headline": a.headline, "action": a.action_required}
             for a in alert_summary.active_alerts[:5]],
            indent=2,
        )
        prompt = PREPAREDNESS_CHECKLIST_PROMPT.format(
            latitude=lat, longitude=lon, alerts_json=alerts_json
        )
        try:
            response_text = await self.llm.complete(prompt, max_tokens=1000)
            return self._parse_json(response_text)
        except Exception as exc:
            logger.warning("Checklist generation failed: %s", exc)
            return self._fallback_checklist(alert_summary)

    async def _generate_sitrep(self, lat, lon, alert_summary, forecast_result, news_items, location_desc, now):
        alerts_text = _format_alerts_text(alert_summary.active_alerts)
        news_text = _format_news_summary(news_items)
        forecast_sum = forecast_result.forecast_summary if forecast_result else ""
        prompt = SITUATION_REPORT_PROMPT.format(
            location_desc=location_desc,
            latitude=lat,
            longitude=lon,
            report_time=now.strftime("%Y-%m-%d %H:%M UTC"),
            alert_count=len(alert_summary.active_alerts),
            max_level=alert_summary.max_alert_level,
            alerts_text=alerts_text,
            forecast_summary=forecast_sum,
            news_text=news_text,
        )
        try:
            response_text = await self.llm.complete(prompt, max_tokens=800)
            return self._parse_json(response_text)
        except Exception as exc:
            logger.warning("SITREP generation failed: %s", exc)
            return {}

    def _parse_json(self, text: str) -> dict:
        import re
        text = re.sub(r"^```[a-z]*\n?", "", text.strip(), flags=re.MULTILINE)
        text = re.sub(r"\n?```$", "", text.strip())
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to extract JSON object
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        return {}

    def _fallback_narrative(self, weather_data, alert_summary) -> dict:
        w = weather_data
        if not w:
            return {
                "headline": "Weather data unavailable",
                "current_conditions": "Unable to retrieve weather data for this location.",
                "7_day_outlook": "No forecast available.",
                "hazard_summary": "No hazard data.",
                "public_advisory": "Check official weather services.",
                "confidence": "LOW",
                "key_message": "Weather data unavailable.",
            }
        hazards = _format_alerts_text(alert_summary.active_alerts if alert_summary else [])
        return {
            "headline": f"Forecast: {w.temperature_current:.1f}Â°C, wind {w.wind_speed:.1f}m/s",
            "current_conditions": (
                f"Current temperature {w.temperature_current:.1f}Â°C (max {w.temperature_max:.1f}Â°C, min {w.temperature_min:.1f}Â°C). "
                f"Wind speed {w.wind_speed:.1f}m/s. Precipitation {w.precipitation:.1f}mm. Humidity {w.humidity:.0f}%."
            ),
            "7_day_outlook": f"{len(w.forecast_days)} days of forecast data available.",
            "hazard_summary": hazards or "No active hazard alerts.",
            "public_advisory": "Monitor official weather services for updates.",
            "confidence": "MEDIUM",
            "key_message": f"Current temperature {w.temperature_current:.1f}Â°C. {len(alert_summary.active_alerts if alert_summary else [])} active alert(s).",
        }

    def _fallback_checklist(self, alert_summary) -> dict:
        actions = [a.action_required for a in (alert_summary.active_alerts[:3] if alert_summary else [])]
        return {
            "priority_actions": actions or ["Monitor weather updates"],
            "preparation_steps": ["Prepare an emergency kit", "Know your evacuation route"],
            "supplies_checklist": ["Water (3L/person/day)", "First aid kit", "Flashlight", "Battery radio", "Non-perishable food (3 days)"],
            "evacuation_guidance": "Follow official instructions from local emergency management.",
            "communication_plan": "Keep phone charged. Know emergency number: 911 (US) or local equivalent.",
            "post_event_safety": ["Inspect home for damage before re-entry", "Avoid downed power lines"],
        }

    def _to_markdown(self, report: ForecastReport, weather_data, alert_summary) -> str:
        lines = [
            f"# Weather & Disaster Forecast Report",
            f"**Location:** ({report.latitude:.4f}, {report.longitude:.4f})  ",
            f"**Generated:** {report.generated_at.strftime('%Y-%m-%d %H:%M UTC')}  ",
            f"**Confidence:** {report.confidence}  ",
            f"**Alert Level:** {report.max_alert_level} ({report.alert_count} active alerts)",
            "",
            "---",
            "",
            f"## Key Message",
            f"> {report.key_message}",
            "",
            f"## Current Conditions",
            report.current_conditions,
            "",
            f"## 7-Day Outlook",
            report.seven_day_outlook,
            "",
            f"## Hazard Summary",
            report.hazard_summary,
            "",
        ]

        if alert_summary and alert_summary.active_alerts:
            lines.append("## Active Alerts")
            for alert in alert_summary.active_alerts:
                lines.append(f"### [{alert.level}] {alert.headline}")
                lines.append(alert.description)
                lines.append(f"**Action:** {alert.action_required}")
                lines.append("")

        lines.append(f"## Public Advisory")
        lines.append(report.public_advisory)
        lines.append("")

        if report.preparedness_checklist:
            lines.append("## Emergency Preparedness Checklist")
            for k, v in report.preparedness_checklist.items():
                lines.append(f"### {k.replace('_', ' ').title()}")
                if isinstance(v, list):
                    for item in v:
                        lines.append(f"- {item}")
                else:
                    lines.append(str(v))
                lines.append("")

        if report.news_summary:
            lines.append("## Recent Disaster News")
            lines.append(report.news_summary)
            lines.append("")

        lines.append("---")
        lines.append(f"*Generated by weather-disaster-agent. Model: {report.model_used}. Not a substitute for official meteorological advisories.*")

        return "\n".join(lines)

