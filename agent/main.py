"""
Weather & Natural Disaster Forecasting Agent — entry point.
Provides both CLI (via Click) and REST API (via FastAPI).
"""
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import click
import uvicorn
import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

# Load .env from project root
load_dotenv(Path(__file__).parent.parent / "config" / ".env")
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def _load_config() -> dict:
    cfg_path = Path(__file__).parent.parent / "config" / "agent_config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            return yaml.safe_load(f)
    return {}


def _load_env() -> dict:
    return {
        "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY", ""),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", ""),
        "OLLAMA_BASE_URL": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "OLLAMA_MODEL": os.getenv("OLLAMA_MODEL", "llama3"),
        "CLAUDE_MODEL": os.getenv("CLAUDE_MODEL", "claude-opus-4-8"),
        "OPENAI_MODEL": os.getenv("OPENAI_MODEL", "gpt-4o"),
        "PRIVACY_MODE": os.getenv("PRIVACY_MODE", "false").lower() == "true",
        "NASA_FIRMS_API_KEY": os.getenv("NASA_FIRMS_API_KEY", ""),
        "HF_TOKEN": os.getenv("HF_TOKEN", ""),
    }


# ------------------------------------------------------------------ #
#  FastAPI Application
# ------------------------------------------------------------------ #
app = FastAPI(
    title="Weather & Disaster Forecasting Agent",
    description="Real-time multi-hazard weather and disaster forecasting for any lat/lon.",
    version="1.0.0",
)

_orchestrator = None


def get_orchestrator():
    global _orchestrator
    if _orchestrator is None:
        from agent.orchestrator import WeatherDisasterOrchestrator
        _orchestrator = WeatherDisasterOrchestrator(_load_config(), _load_env())
    return _orchestrator


class ForecastRequest(BaseModel):
    latitude: float = Field(..., ge=-90, le=90, description="Latitude in decimal degrees")
    longitude: float = Field(..., ge=-180, le=180, description="Longitude in decimal degrees")
    radius_km: float = Field(500, ge=10, le=5000, description="Search radius for earthquakes/fires")
    location_name: str = Field("", description="Optional human-readable location name")


class KnowledgeUpdateResponse(BaseModel):
    new_papers: int
    total_known: int
    message: str


@app.get("/health")
async def health():
    return {"status": "ok", "service": "weather-disaster-agent"}


@app.post("/api/v1/forecast")
async def forecast_endpoint(req: ForecastRequest):
    """Run full forecast pipeline for the given lat/lon."""
    orch = get_orchestrator()
    try:
        result = await orch.forecast(
            latitude=req.latitude,
            longitude=req.longitude,
            radius_km=req.radius_km,
            location_name=req.location_name,
        )
        return result
    except Exception as exc:
        logger.error("Forecast failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/forecast")
async def forecast_get(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(500, ge=10, le=5000),
    location_name: str = Query(""),
):
    """GET version of forecast (convenient for browser/curl)."""
    orch = get_orchestrator()
    try:
        result = await orch.forecast(
            latitude=lat, longitude=lon, radius_km=radius_km, location_name=location_name
        )
        return result
    except Exception as exc:
        logger.error("Forecast failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/forecast/markdown")
async def forecast_markdown(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    location_name: str = Query(""),
):
    """Return forecast as raw Markdown."""
    orch = get_orchestrator()
    result = await orch.forecast(latitude=lat, longitude=lon, location_name=location_name)
    md = result.get("report", {}).get("raw_markdown", "No report generated.")
    return PlainTextResponse(md, media_type="text/markdown")


@app.get("/api/v1/sessions")
async def list_sessions(limit: int = Query(10, ge=1, le=100)):
    return get_orchestrator().get_recent_sessions(limit)


@app.get("/api/v1/alerts/history")
async def alert_history(
    hazard_type: str = Query("", description="Filter by hazard type (optional)"),
    limit: int = Query(50, ge=1, le=500),
):
    ht = hazard_type or None
    return get_orchestrator().get_alert_history(ht, limit)


@app.post("/api/v1/knowledge/update")
async def knowledge_update():
    """Trigger an immediate knowledge base update."""
    result = await get_orchestrator().update_knowledge()
    return KnowledgeUpdateResponse(
        new_papers=result.get("new_papers", 0),
        total_known=result.get("total_known", 0),
        message=result.get("message", "Update complete"),
    )


@app.get("/api/v1/cost")
async def cost_report():
    return {"cost_by_model": get_orchestrator().get_cost_report()}


@app.get("/api/v1/stats")
async def stats():
    return get_orchestrator().get_stats()


@app.get("/metrics")
async def prometheus_metrics():
    return PlainTextResponse(get_orchestrator().get_prometheus_metrics(), media_type="text/plain")


# ------------------------------------------------------------------ #
#  Click CLI
# ------------------------------------------------------------------ #
@click.group()
def cli():
    """Weather & Natural Disaster Forecasting Agent CLI."""
    pass


@cli.command()
@click.option("--lat", required=True, type=float, help="Latitude (decimal degrees)")
@click.option("--lon", required=True, type=float, help="Longitude (decimal degrees)")
@click.option("--radius", default=500, type=float, help="Search radius in km (default: 500)")
@click.option("--name", default="", help="Human-readable location name")
@click.option("--output", default="console", type=click.Choice(["console", "json", "markdown"]), help="Output format")
@click.option("--save", default="", help="Save output to file path")
def forecast(lat, lon, radius, name, output, save):
    """Run a full forecast for a lat/lon location."""
    config = _load_config()
    env = _load_env()

    from agent.orchestrator import WeatherDisasterOrchestrator
    orch = WeatherDisasterOrchestrator(config, env)

    result = asyncio.run(orch.forecast(latitude=lat, longitude=lon, radius_km=radius, location_name=name))

    if output == "json":
        out = json.dumps(result, indent=2, default=str)
    elif output == "markdown":
        out = result.get("report", {}).get("raw_markdown", json.dumps(result, indent=2, default=str))
    else:
        # Console summary
        report = result.get("report", {})
        alerts = result.get("alerts", {})
        lines = [
            f"\n{'='*60}",
            f"  WEATHER & DISASTER FORECAST",
            f"  Location: {name or f'({lat:.4f}, {lon:.4f})'}",
            f"  Session: {result.get('session_id')}",
            f"{'='*60}",
            "",
            f"KEY MESSAGE: {report.get('key_message', 'N/A')}",
            "",
            f"ALERT LEVEL: {alerts.get('max_level', 'NONE')} ({alerts.get('count', 0)} active alert(s))",
        ]
        if alerts.get("active_alerts"):
            lines.append("")
            lines.append("ACTIVE ALERTS:")
            for a in alerts["active_alerts"]:
                lines.append(f"  [{a['level']}] {a['headline']}")
                lines.append(f"         → {a['action_required']}")
        lines += [
            "",
            "CURRENT CONDITIONS:",
            f"  {report.get('current_conditions', 'N/A')}",
            "",
            "7-DAY OUTLOOK:",
            f"  {report.get('seven_day_outlook', 'N/A')}",
            "",
            "PUBLIC ADVISORY:",
            f"  {report.get('public_advisory', 'N/A')}",
            "",
            f"Data confidence: {report.get('confidence', 'N/A')} | LLM: {report.get('model_used', 'N/A')}",
            f"{'='*60}",
        ]
        out = "\n".join(lines)

    if save:
        Path(save).write_text(out, encoding="utf-8")
        click.echo(f"Output saved to {save}")
    else:
        click.echo(out)


@cli.command()
@click.option("--limit", default=10, help="Number of sessions to show")
def history(limit):
    """Show recent forecast sessions."""
    config = _load_config()
    env = _load_env()
    from agent.orchestrator import WeatherDisasterOrchestrator
    orch = WeatherDisasterOrchestrator(config, env)
    sessions = orch.get_recent_sessions(limit)
    if not sessions:
        click.echo("No forecast sessions found.")
        return
    click.echo(f"\n{'='*70}")
    click.echo(f"  RECENT FORECAST SESSIONS (last {limit})")
    click.echo(f"{'='*70}")
    for s in sessions:
        click.echo(
            f"  [{s.get('session_id','?')[:8]}] "
            f"({s.get('latitude','?'):.3f}, {s.get('longitude','?'):.3f}) "
            f"alerts={s.get('alert_count',0)} level={s.get('max_alert_level','?')} "
            f"at {s.get('created_at','?')[:16]}"
        )


@cli.command("update-knowledge")
def update_knowledge():
    """Trigger immediate knowledge base update from ArXiv + Semantic Scholar."""
    config = _load_config()
    env = _load_env()
    from agent.orchestrator import WeatherDisasterOrchestrator
    orch = WeatherDisasterOrchestrator(config, env)
    result = asyncio.run(orch.update_knowledge())
    click.echo(f"Knowledge update complete: {result.get('new_papers', 0)} new papers added.")


@cli.command("cost-report")
def cost_report():
    """Show LLM API cost summary."""
    config = _load_config()
    env = _load_env()
    from agent.orchestrator import WeatherDisasterOrchestrator
    orch = WeatherDisasterOrchestrator(config, env)
    rows = orch.get_cost_report()
    if not rows:
        click.echo("No LLM usage recorded yet.")
        return
    click.echo(f"\n{'='*50}")
    click.echo("  LLM COST REPORT")
    click.echo(f"{'='*50}")
    for row in rows:
        click.echo(
            f"  {row.get('provider','?')} / {row.get('model','?')}: "
            f"in={row.get('input_tokens',0)} out={row.get('output_tokens',0)} "
            f"cost=${row.get('cost_usd',0):.4f}"
        )


@cli.command()
@click.option("--host", default="0.0.0.0", help="Server host")
@click.option("--port", default=8013, type=int, help="Server port")
@click.option("--start-scheduler", is_flag=True, default=False, help="Start weekly knowledge update scheduler")
def serve(host, port, start_scheduler):
    """Start the FastAPI REST server."""
    if start_scheduler:
        config = _load_config()
        env = _load_env()
        from agent.orchestrator import WeatherDisasterOrchestrator
        orch = WeatherDisasterOrchestrator(config, env)
        orch.start_scheduler()
        # Replace global orchestrator so serve reuses it
        global _orchestrator
        _orchestrator = orch

    click.echo(f"Starting weather-disaster-agent on http://{host}:{port}")
    uvicorn.run("agent.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    cli()
