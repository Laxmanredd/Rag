"""
Monitoring — structured JSON logging + SQLite metrics store.
Tracks every query: latency breakdown, retrieval scores, token usage, errors.
"""

import json
import logging
import logging.handlers
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from exceptions import MonitoringError

# ── Paths ─────────────────────────────────────────────────────────────────────

LOGS_DIR = Path("./logs")
DB_PATH = Path("./monitoring.db")
LOG_FILE = LOGS_DIR / "rag_pipeline.log"
MAX_LOG_BYTES = 5 * 1024 * 1024   # 5 MB per log file
BACKUP_COUNT = 3


# ── Logging Setup ─────────────────────────────────────────────────────────────

def setup_logging():
    LOGS_DIR.mkdir(exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Console handler — human-readable
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S"
    ))

    # Rotating file handler — JSON lines for machine parsing
    file_handler = logging.handlers.RotatingFileHandler(
        LOG_FILE, maxBytes=MAX_LOG_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(_JsonFormatter())

    root_logger.addHandler(console)
    root_logger.addHandler(file_handler)


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_obj = {
            "ts": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            log_obj["exc"] = self.formatException(record.exc_info)
        return json.dumps(log_obj)


# ── SQLite Metrics Store ──────────────────────────────────────────────────────

class Monitor:
    """
    Persists per-query metrics to SQLite.
    All writes are fire-and-forget — errors are logged but never propagate.
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._init_db()

    def _init_db(self):
        try:
            with self._conn() as conn:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS queries (
                        id          INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts          TEXT    NOT NULL,
                        query       TEXT    NOT NULL,
                        success     INTEGER NOT NULL DEFAULT 1,
                        error_type  TEXT,
                        chunk_count INTEGER DEFAULT 0,
                        dense_ms    REAL    DEFAULT 0,
                        sparse_ms   REAL    DEFAULT 0,
                        rerank_ms   REAL    DEFAULT 0,
                        groq_ms     REAL    DEFAULT 0,
                        total_ms    REAL    DEFAULT 0,
                        sources     TEXT,
                        model       TEXT
                    );

                    CREATE TABLE IF NOT EXISTS uploads (
                        id          INTEGER PRIMARY KEY AUTOINCREMENT,
                        ts          TEXT    NOT NULL,
                        file_name   TEXT    NOT NULL,
                        file_type   TEXT,
                        chunk_count INTEGER DEFAULT 0,
                        success     INTEGER NOT NULL DEFAULT 1,
                        error_type  TEXT
                    );
                """)
        except Exception as e:
            self.logger.error(f"DB init failed: {e}")

    def log_query(
        self,
        query: str,
        success: bool,
        timings: Dict[str, float],
        chunk_count: int = 0,
        sources: Optional[List[str]] = None,
        model: str = "",
        error_type: str = "",
        total_ms: float = 0.0,
    ):
        try:
            with self._conn() as conn:
                conn.execute(
                    """INSERT INTO queries
                       (ts, query, success, error_type, chunk_count,
                        dense_ms, sparse_ms, rerank_ms, groq_ms, total_ms, sources, model)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        datetime.utcnow().isoformat() + "Z",
                        query[:500],
                        int(success),
                        error_type,
                        chunk_count,
                        timings.get("dense_ms", 0),
                        timings.get("sparse_ms", 0),
                        timings.get("rerank_ms", 0),
                        timings.get("groq_latency_ms", 0),
                        total_ms,
                        json.dumps(sources or []),
                        model,
                    )
                )
        except Exception as e:
            self.logger.warning(f"Failed to log query metric: {e}")

    def log_upload(
        self,
        file_name: str,
        file_type: str,
        chunk_count: int,
        success: bool,
        error_type: str = "",
    ):
        try:
            with self._conn() as conn:
                conn.execute(
                    """INSERT INTO uploads (ts, file_name, file_type, chunk_count, success, error_type)
                       VALUES (?,?,?,?,?,?)""",
                    (
                        datetime.utcnow().isoformat() + "Z",
                        file_name,
                        file_type,
                        chunk_count,
                        int(success),
                        error_type,
                    )
                )
        except Exception as e:
            self.logger.warning(f"Failed to log upload metric: {e}")

    # ── Dashboard Data ────────────────────────────────────────────────────────

    def get_query_stats(self) -> Dict[str, Any]:
        """Aggregate stats for the monitoring dashboard."""
        try:
            with self._conn() as conn:
                row = conn.execute("""
                    SELECT
                        COUNT(*)                            AS total_queries,
                        SUM(success)                        AS successful,
                        COUNT(*) - SUM(success)             AS failed,
                        ROUND(AVG(total_ms), 1)             AS avg_total_ms,
                        ROUND(AVG(dense_ms), 1)             AS avg_dense_ms,
                        ROUND(AVG(rerank_ms), 1)            AS avg_rerank_ms,
                        ROUND(AVG(groq_ms), 1)              AS avg_groq_ms,
                        ROUND(AVG(chunk_count), 1)          AS avg_chunks
                    FROM queries
                """).fetchone()

                recent = conn.execute("""
                    SELECT ts, query, success, total_ms, chunk_count, error_type
                    FROM queries
                    ORDER BY id DESC LIMIT 20
                """).fetchall()

            cols = ["ts", "query", "success", "total_ms", "chunk_count", "error_type"]
            recent_dicts = [dict(zip(cols, r)) for r in recent]

            return {
                "total_queries": row[0] or 0,
                "successful": row[1] or 0,
                "failed": row[2] or 0,
                "avg_total_ms": row[3] or 0,
                "avg_dense_ms": row[4] or 0,
                "avg_rerank_ms": row[5] or 0,
                "avg_groq_ms": row[6] or 0,
                "avg_chunks": row[7] or 0,
                "recent": recent_dicts,
            }
        except Exception as e:
            self.logger.warning(f"Failed to fetch query stats: {e}")
            return {}

    def get_upload_stats(self) -> List[Dict[str, Any]]:
        try:
            with self._conn() as conn:
                rows = conn.execute("""
                    SELECT ts, file_name, file_type, chunk_count, success, error_type
                    FROM uploads ORDER BY id DESC LIMIT 50
                """).fetchall()
            cols = ["ts", "file_name", "file_type", "chunk_count", "success", "error_type"]
            return [dict(zip(cols, r)) for r in rows]
        except Exception as e:
            self.logger.warning(f"Failed to fetch upload stats: {e}")
            return []

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _conn() -> sqlite3.Connection:
        return sqlite3.connect(str(DB_PATH), timeout=10)
