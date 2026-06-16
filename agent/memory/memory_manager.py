"""
SQLite-backed persistent memory manager.
Tables: forecast_sessions, alert_history, llm_cost_log, knowledge_hashes
"""
import hashlib
import json
import logging
import sqlite3
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class MemoryManager:
    def __init__(self, db_path: str = "./data/agent_memory.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_db(self):
        with self._lock:
            conn = self._conn()
            try:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS forecast_sessions (
                        id              INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id      TEXT UNIQUE,
                        latitude        REAL NOT NULL,
                        longitude       REAL NOT NULL,
                        query_time      TEXT NOT NULL,
                        location_name   TEXT DEFAULT '',
                        radius_km       REAL DEFAULT 500,
                        temp_current    REAL,
                        temp_max        REAL,
                        temp_min        REAL,
                        precipitation   REAL,
                        wind_speed      REAL,
                        wind_direction  REAL,
                        humidity        REAL,
                        pressure        REAL,
                        alert_count     INTEGER DEFAULT 0,
                        max_alert_level TEXT DEFAULT 'NONE',
                        earthquake_count INTEGER DEFAULT 0,
                        fire_count       INTEGER DEFAULT 0,
                        news_count       INTEGER DEFAULT 0,
                        forecast_confidence TEXT DEFAULT 'MEDIUM',
                        report_headline TEXT DEFAULT '',
                        llm_model       TEXT DEFAULT '',
                        collection_errors TEXT DEFAULT '[]',
                        raw_report_json TEXT DEFAULT '{}',
                        created_at      TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS alert_history (
                        id              INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id      TEXT NOT NULL,
                        hazard_type     TEXT NOT NULL,
                        level           TEXT NOT NULL,
                        level_int       INTEGER NOT NULL,
                        headline        TEXT NOT NULL,
                        triggered_value REAL,
                        threshold_value REAL,
                        unit            TEXT,
                        action_required TEXT,
                        latitude        REAL,
                        longitude       REAL,
                        alert_time      TEXT NOT NULL,
                        FOREIGN KEY (session_id) REFERENCES forecast_sessions(session_id)
                    );

                    CREATE TABLE IF NOT EXISTS llm_cost_log (
                        id          INTEGER PRIMARY KEY AUTOINCREMENT,
                        provider    TEXT NOT NULL,
                        model       TEXT NOT NULL,
                        task        TEXT DEFAULT '',
                        input_tokens  INTEGER DEFAULT 0,
                        output_tokens INTEGER DEFAULT 0,
                        cost_usd    REAL DEFAULT 0.0,
                        logged_at   TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS knowledge_hashes (
                        paper_hash  TEXT PRIMARY KEY,
                        title       TEXT,
                        added_at    TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_sessions_lat_lon ON forecast_sessions(latitude, longitude);
                    CREATE INDEX IF NOT EXISTS idx_sessions_query_time ON forecast_sessions(query_time);
                    CREATE INDEX IF NOT EXISTS idx_alerts_session ON alert_history(session_id);
                    CREATE INDEX IF NOT EXISTS idx_alerts_hazard ON alert_history(hazard_type);
                """)
                conn.commit()
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Forecast sessions
    # ------------------------------------------------------------------
    def save_session(self, session_id: str, data: dict, report=None, alerts=None, collection_errors=None):
        """Persist a forecast session."""
        with self._lock:
            conn = self._conn()
            try:
                now = datetime.now(timezone.utc).isoformat()
                w = data.get("weather") or {}
                if hasattr(w, "__dict__"):
                    w = w.__dict__

                report_headline = ""
                llm_model = ""
                forecast_confidence = "MEDIUM"
                raw_report_json = "{}"
                if report:
                    report_headline = getattr(report, "headline", "")
                    llm_model = getattr(report, "model_used", "")
                    forecast_confidence = getattr(report, "confidence", "MEDIUM")
                    try:
                        raw_report_json = json.dumps({
                            "headline": report_headline,
                            "current_conditions": getattr(report, "current_conditions", ""),
                            "seven_day_outlook": getattr(report, "seven_day_outlook", ""),
                            "hazard_summary": getattr(report, "hazard_summary", ""),
                            "public_advisory": getattr(report, "public_advisory", ""),
                            "key_message": getattr(report, "key_message", ""),
                        })
                    except Exception:
                        pass

                conn.execute(
                    """
                    INSERT OR REPLACE INTO forecast_sessions
                    (session_id, latitude, longitude, query_time, location_name, radius_km,
                     temp_current, temp_max, temp_min, precipitation, wind_speed, wind_direction,
                     humidity, pressure, alert_count, max_alert_level, earthquake_count,
                     fire_count, news_count, forecast_confidence, report_headline, llm_model,
                     collection_errors, raw_report_json, created_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        session_id,
                        data.get("latitude"),
                        data.get("longitude"),
                        data.get("query_time", now),
                        data.get("location_name", ""),
                        data.get("radius_km", 500),
                        w.get("temperature_current"),
                        w.get("temperature_max"),
                        w.get("temperature_min"),
                        w.get("precipitation"),
                        w.get("wind_speed"),
                        w.get("wind_direction"),
                        w.get("humidity"),
                        w.get("pressure"),
                        len(getattr(alerts, "active_alerts", []) if alerts else []),
                        getattr(alerts, "max_alert_level", "NONE") if alerts else "NONE",
                        len(data.get("earthquakes", [])),
                        len(data.get("fires", [])),
                        len(data.get("news_items", [])),
                        forecast_confidence,
                        report_headline,
                        llm_model,
                        json.dumps(collection_errors or []),
                        raw_report_json,
                        now,
                    ),
                )

                # Save alerts
                if alerts and alerts.active_alerts:
                    for alert in alerts.active_alerts:
                        conn.execute(
                            """
                            INSERT INTO alert_history
                            (session_id, hazard_type, level, level_int, headline, triggered_value,
                             threshold_value, unit, action_required, latitude, longitude, alert_time)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                            """,
                            (
                                session_id,
                                alert.hazard_type,
                                alert.level,
                                alert.level_int,
                                alert.headline,
                                alert.triggered_value,
                                alert.threshold_value,
                                alert.unit,
                                alert.action_required,
                                data.get("latitude"),
                                data.get("longitude"),
                                now,
                            ),
                        )
                conn.commit()
            finally:
                conn.close()

    def get_recent_sessions(self, limit: int = 10) -> list:
        with self._lock:
            conn = self._conn()
            try:
                rows = conn.execute(
                    "SELECT * FROM forecast_sessions ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._lock:
            conn = self._conn()
            try:
                row = conn.execute(
                    "SELECT * FROM forecast_sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                return dict(row) if row else None
            finally:
                conn.close()

    def get_alert_history(self, hazard_type: Optional[str] = None, limit: int = 50) -> list:
        with self._lock:
            conn = self._conn()
            try:
                if hazard_type:
                    rows = conn.execute(
                        "SELECT * FROM alert_history WHERE hazard_type = ? ORDER BY alert_time DESC LIMIT ?",
                        (hazard_type, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM alert_history ORDER BY alert_time DESC LIMIT ?", (limit,)
                    ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def get_stats(self) -> dict:
        with self._lock:
            conn = self._conn()
            try:
                sessions = conn.execute("SELECT COUNT(*) FROM forecast_sessions").fetchone()[0]
                alerts = conn.execute("SELECT COUNT(*) FROM alert_history").fetchone()[0]
                papers = conn.execute("SELECT COUNT(*) FROM knowledge_hashes").fetchone()[0]
                cost_row = conn.execute("SELECT SUM(cost_usd) FROM llm_cost_log").fetchone()
                total_cost = cost_row[0] or 0.0
                return {
                    "total_sessions": sessions,
                    "total_alerts_logged": alerts,
                    "total_papers_indexed": papers,
                    "total_llm_cost_usd": round(total_cost, 4),
                }
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # LLM cost logging
    # ------------------------------------------------------------------
    def log_llm_cost(self, provider: str, model: str, task: str, input_tokens: int, output_tokens: int, cost_usd: float):
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    "INSERT INTO llm_cost_log (provider, model, task, input_tokens, output_tokens, cost_usd, logged_at) VALUES (?,?,?,?,?,?,?)",
                    (provider, model, task, input_tokens, output_tokens, cost_usd, datetime.now(timezone.utc).isoformat()),
                )
                conn.commit()
            finally:
                conn.close()

    def get_cost_summary(self, days: int = 30) -> dict:
        with self._lock:
            conn = self._conn()
            try:
                cutoff = datetime.now(timezone.utc).isoformat()[:10]  # approximate
                rows = conn.execute(
                    "SELECT provider, model, SUM(input_tokens) as input_tokens, "
                    "SUM(output_tokens) as output_tokens, SUM(cost_usd) as cost_usd "
                    "FROM llm_cost_log GROUP BY provider, model"
                ).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Knowledge deduplication
    # ------------------------------------------------------------------
    def is_known_paper(self, url_or_doi: str) -> bool:
        paper_hash = hashlib.sha256(url_or_doi.encode()).hexdigest()
        with self._lock:
            conn = self._conn()
            try:
                row = conn.execute(
                    "SELECT 1 FROM knowledge_hashes WHERE paper_hash = ?", (paper_hash,)
                ).fetchone()
                return row is not None
            finally:
                conn.close()

    def mark_paper_known(self, url_or_doi: str, title: str = ""):
        paper_hash = hashlib.sha256(url_or_doi.encode()).hexdigest()
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    "INSERT OR IGNORE INTO knowledge_hashes (paper_hash, title, added_at) VALUES (?,?,?)",
                    (paper_hash, title, datetime.now(timezone.utc).isoformat()),
                )
                conn.commit()
            finally:
                conn.close()

    def get_known_paper_hashes(self) -> set:
        with self._lock:
            conn = self._conn()
            try:
                rows = conn.execute("SELECT paper_hash FROM knowledge_hashes").fetchall()
                return {r[0] for r in rows}
            finally:
                conn.close()
