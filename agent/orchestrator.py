"""
WeatherDisasterOrchestrator — core agent decision loop.
Coordinates data collection → forecasting → alert evaluation → report generation.
"""
import asyncio
import logging
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)


class WeatherDisasterOrchestrator:
    """
    Top-level orchestrator for the weather-disaster-agent.
    All modules are lazily initialised to avoid import-time side effects.
    """

    def __init__(self, config: dict, env: dict):
        self.config = config
        self.env = env
        self._memory = None
        self._llm = None
        self._hf = None
        self._collector = None
        self._forecast_engine = None
        self._alert_manager = None
        self._report_generator = None
        self._knowledge_updater = None

    # ------------------------------------------------------------------
    # Lazy initialisers
    # ------------------------------------------------------------------
    def _get_memory(self):
        if self._memory is None:
            from agent.memory.memory_manager import MemoryManager
            db_path = self.config.get("memory", {}).get("db_path", "./data/agent_memory.db")
            self._memory = MemoryManager(db_path)
        return self._memory

    def _get_llm(self):
        if self._llm is None:
            from tools.llm_client import UnifiedLLMClient
            self._llm = UnifiedLLMClient(self.config.get("llm", {}), self._get_memory())
        return self._llm

    def _get_hf(self):
        if self._hf is None:
            from tools.hf_model_manager import HFModelManager
            self._hf = HFModelManager(self.config.get("hf_models", {}))
        return self._hf

    def _get_collector(self):
        if self._collector is None:
            from agent.modules.data_collector import DataCollector
            self._collector = DataCollector(
                self.config.get("data_collection", {}),
                nasa_firms_api_key=self.env.get("NASA_FIRMS_API_KEY", ""),
            )
        return self._collector

    def _get_forecast_engine(self):
        if self._forecast_engine is None:
            from agent.modules.forecast_engine import ForecastEngine
            self._forecast_engine = ForecastEngine(self.config.get("forecast", {}), self._get_hf())
        return self._forecast_engine

    def _get_alert_manager(self):
        if self._alert_manager is None:
            from agent.modules.alert_manager import AlertManager
            self._alert_manager = AlertManager(self.config)
        return self._alert_manager

    def _get_report_generator(self):
        if self._report_generator is None:
            from agent.modules.report_generator import ReportGenerator
            self._report_generator = ReportGenerator(self.config, self._get_llm(), self._get_hf())
        return self._report_generator

    def _get_knowledge_updater(self):
        if self._knowledge_updater is None:
            from tools.knowledge_updater import KnowledgeUpdater
            self._knowledge_updater = KnowledgeUpdater(
                self.config.get("knowledge_updater", {}), self._get_memory()
            )
        return self._knowledge_updater

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------
    async def forecast(
        self,
        latitude: float,
        longitude: float,
        radius_km: float = 500,
        location_name: str = "",
        satellite_image_path: Optional[str] = None,
    ) -> dict:
        """
        Full pipeline: collect → forecast → alert → report.
        Returns structured dict with all outputs.
        """
        session_id = str(uuid.uuid4())[:12]
        logger.info("Session %s — forecast for (%.4f, %.4f)", session_id, latitude, longitude)

        # Step 1: Collect all data sources in parallel
        logger.info("Step 1: Collecting data sources...")
        collected = await self._get_collector().collect_all(latitude, longitude, radius_km)

        if collected.collection_errors:
            logger.warning("Collection errors: %s", collected.collection_errors)

        # Step 2: Run time-series forecast + satellite analysis
        logger.info("Step 2: Running forecast engine...")
        forecast_result = await self._get_forecast_engine().forecast(
            collected.weather, satellite_image_path
        )

        # Step 3: Evaluate hazard alerts
        logger.info("Step 3: Evaluating hazard alerts...")
        alert_summary = self._get_alert_manager().evaluate(
            latitude=latitude,
            longitude=longitude,
            weather_data=collected.weather,
            earthquakes=collected.earthquakes,
            fires=collected.fires,
            forecast_result=forecast_result,
        )
        logger.info(
            "Alerts: %d active, max level: %s",
            len(alert_summary.active_alerts),
            alert_summary.max_alert_level,
        )

        # Step 4: Generate LLM report
        logger.info("Step 4: Generating forecast report...")
        report = await self._get_report_generator().generate(
            latitude=latitude,
            longitude=longitude,
            weather_data=collected.weather,
            forecast_result=forecast_result,
            alert_summary=alert_summary,
            news_items=collected.news_items,
            location_name=location_name,
        )

        # Step 5: Persist session
        logger.info("Step 5: Persisting session...")
        self._get_memory().save_session(
            session_id=session_id,
            data={
                "latitude": latitude,
                "longitude": longitude,
                "location_name": location_name,
                "radius_km": radius_km,
                "query_time": collected.query_time.isoformat(),
                "weather": collected.weather,
                "earthquakes": collected.earthquakes,
                "fires": collected.fires,
                "news_items": collected.news_items,
            },
            report=report,
            alerts=alert_summary,
            collection_errors=collected.collection_errors,
        )

        return {
            "session_id": session_id,
            "latitude": latitude,
            "longitude": longitude,
            "location_name": location_name,
            "query_time": collected.query_time.isoformat(),
            "weather": self._weather_to_dict(collected.weather),
            "earthquake_count": len(collected.earthquakes),
            "fire_count": len(collected.fires),
            "news_count": len(collected.news_items),
            "alerts": {
                "count": len(alert_summary.active_alerts),
                "max_level": alert_summary.max_alert_level,
                "max_level_int": alert_summary.max_alert_level_int,
                "all_clear": alert_summary.all_clear,
                "life_safety_risk": alert_summary.life_safety_risk,
                "active_alerts": [
                    {
                        "hazard_type": a.hazard_type,
                        "level": a.level,
                        "headline": a.headline,
                        "description": a.description,
                        "action_required": a.action_required,
                        "triggered_value": a.triggered_value,
                        "unit": a.unit,
                    }
                    for a in alert_summary.active_alerts
                ],
                "recommended_actions": alert_summary.recommended_actions,
            },
            "forecast": {
                "summary": forecast_result.forecast_summary,
                "data_quality_score": forecast_result.data_quality_score,
                "temperature_trend": forecast_result.temperature_forecast.trend if forecast_result.temperature_forecast else "unknown",
                "precipitation_trend": forecast_result.precipitation_forecast.trend if forecast_result.precipitation_forecast else "unknown",
            },
            "report": {
                "headline": report.headline,
                "current_conditions": report.current_conditions,
                "seven_day_outlook": report.seven_day_outlook,
                "hazard_summary": report.hazard_summary,
                "public_advisory": report.public_advisory,
                "confidence": report.confidence,
                "key_message": report.key_message,
                "preparedness_checklist": report.preparedness_checklist,
                "situation_report": report.situation_report,
                "news_summary": report.news_summary,
                "model_used": report.model_used,
                "raw_markdown": report.raw_markdown,
            },
            "collection_errors": collected.collection_errors,
        }

    def _weather_to_dict(self, w) -> dict:
        if w is None:
            return {}
        return {
            "temperature_current": w.temperature_current,
            "temperature_max": w.temperature_max,
            "temperature_min": w.temperature_min,
            "precipitation": w.precipitation,
            "wind_speed": w.wind_speed,
            "wind_direction": w.wind_direction,
            "humidity": w.humidity,
            "pressure": w.pressure,
            "cloud_cover": w.cloud_cover,
            "uv_index": w.uv_index,
            "visibility": w.visibility,
            "forecast_days": w.forecast_days,
        }

    # ------------------------------------------------------------------
    # Standalone operations
    # ------------------------------------------------------------------
    async def update_knowledge(self) -> dict:
        """Trigger knowledge base update from ArXiv + Semantic Scholar."""
        updater = self._get_knowledge_updater()
        return await updater.run_update()

    def start_scheduler(self):
        """Start the APScheduler for weekly knowledge updates."""
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger
            scheduler = BackgroundScheduler()
            ku_config = self.config.get("knowledge_updater", {})
            scheduler.add_job(
                lambda: asyncio.run(self.update_knowledge()),
                CronTrigger(
                    day_of_week=ku_config.get("schedule_day", "sun"),
                    hour=ku_config.get("schedule_hour", 2),
                    minute=ku_config.get("schedule_minute", 0),
                ),
                id="weekly_knowledge_update",
                replace_existing=True,
            )
            scheduler.start()
            logger.info("Scheduler started: weekly knowledge update.")
            return scheduler
        except ImportError:
            logger.warning("APScheduler not installed — knowledge auto-update disabled.")
            return None

    def get_stats(self) -> dict:
        return self._get_memory().get_stats()

    def get_cost_report(self) -> list:
        return self._get_memory().get_cost_summary()

    def get_recent_sessions(self, limit: int = 10) -> list:
        return self._get_memory().get_recent_sessions(limit)

    def get_alert_history(self, hazard_type: Optional[str] = None, limit: int = 50) -> list:
        return self._get_memory().get_alert_history(hazard_type, limit)

    def get_prometheus_metrics(self) -> str:
        stats = self.get_stats()
        cost = self.get_cost_summary_total()
        lines = [
            "# HELP weather_agent_sessions_total Total forecast sessions run",
            "# TYPE weather_agent_sessions_total counter",
            f"weather_agent_sessions_total {stats.get('total_sessions', 0)}",
            "# HELP weather_agent_alerts_total Total hazard alerts logged",
            "# TYPE weather_agent_alerts_total counter",
            f"weather_agent_alerts_total {stats.get('total_alerts_logged', 0)}",
            "# HELP weather_agent_papers_indexed Total research papers indexed",
            "# TYPE weather_agent_papers_indexed gauge",
            f"weather_agent_papers_indexed {stats.get('total_papers_indexed', 0)}",
            "# HELP weather_agent_llm_cost_usd_total Total LLM API cost in USD",
            "# TYPE weather_agent_llm_cost_usd_total counter",
            f"weather_agent_llm_cost_usd_total {stats.get('total_llm_cost_usd', 0):.4f}",
        ]
        return "\n".join(lines) + "\n"

    def get_cost_summary_total(self) -> float:
        stats = self.get_stats()
        return stats.get("total_llm_cost_usd", 0.0)
