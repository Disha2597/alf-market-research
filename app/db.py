"""
Persistence layer.

Three tables, deliberately simple:
  - feedback_log        : every HITL action a human ever took, ever. This is
                           the ONLY training signal for the meta-learning DAG.
  - pipeline_config      : versioned scoring weights + enrichment prompt.
                           score_and_sort always reads the latest row.
  - facilities_cache     : avoid re-enriching the same facility every run.
"""
import sqlite3
import json
import time
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "alf.sqlite3"
DB_PATH.parent.mkdir(exist_ok=True)

DEFAULT_CONFIG = {
    "version": 1,
    "weights": {"distance": 0.5, "beds": 0.2, "avg_fees": 0.3},
    # lower avg_fees is better, more beds is "better" (more capacity/choice),
    # lower distance is better. score_and_sort normalizes direction.
    "enrichment_prompt_notes": "Prioritize primary-source confirmation (state licensing site, facility's own site) over aggregator listings when identifying management company and ACO affiliation.",
}


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = _conn()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS feedback_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            zip_code TEXT,
            action TEXT,
            payload TEXT,
            config_version INTEGER,
            created_at REAL
        );
        CREATE TABLE IF NOT EXISTS pipeline_config (
            version INTEGER PRIMARY KEY,
            config_json TEXT,
            created_at REAL,
            status TEXT DEFAULT 'active'
        );
        CREATE TABLE IF NOT EXISTS facilities_cache (
            facility_id TEXT PRIMARY KEY,
            zip_code TEXT,
            record_json TEXT,
            enriched_json TEXT,
            updated_at REAL
        );
        """
    )
    cur = conn.execute("SELECT COUNT(*) c FROM pipeline_config")
    if cur.fetchone()["c"] == 0:
        conn.execute(
            "INSERT INTO pipeline_config (version, config_json, created_at, status) VALUES (?,?,?,?)",
            (1, json.dumps(DEFAULT_CONFIG), time.time(), "active"),
        )
    conn.commit()
    conn.close()


def get_active_config() -> dict:
    conn = _conn()
    row = conn.execute(
        "SELECT * FROM pipeline_config WHERE status='active' ORDER BY version DESC LIMIT 1"
    ).fetchone()
    conn.close()
    return json.loads(row["config_json"])


def commit_new_config(new_config: dict) -> int:
    conn = _conn()
    next_version = new_config.get("version")
    conn.execute(
        "INSERT INTO pipeline_config (version, config_json, created_at, status) VALUES (?,?,?, 'active')",
        (next_version, json.dumps(new_config), time.time()),
    )
    conn.execute(
        "UPDATE pipeline_config SET status='superseded' WHERE version != ?",
        (next_version,),
    )
    conn.commit()
    conn.close()
    return next_version


def log_feedback(session_id: str, zip_code: str, action: str, payload: dict, config_version: int):
    conn = _conn()
    conn.execute(
        "INSERT INTO feedback_log (session_id, zip_code, action, payload, config_version, created_at) VALUES (?,?,?,?,?,?)",
        (session_id, zip_code, action, json.dumps(payload), config_version, time.time()),
    )
    conn.commit()
    conn.close()


def all_feedback() -> list[dict]:
    conn = _conn()
    rows = conn.execute("SELECT * FROM feedback_log ORDER BY created_at ASC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def cache_get(facility_id: str):
    conn = _conn()
    row = conn.execute(
        "SELECT * FROM facilities_cache WHERE facility_id=?", (facility_id,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def cache_put(facility_id: str, zip_code: str, record: dict, enriched: dict):
    conn = _conn()
    conn.execute(
        """INSERT INTO facilities_cache (facility_id, zip_code, record_json, enriched_json, updated_at)
           VALUES (?,?,?,?,?)
           ON CONFLICT(facility_id) DO UPDATE SET
             record_json=excluded.record_json,
             enriched_json=excluded.enriched_json,
             updated_at=excluded.updated_at""",
        (facility_id, zip_code, json.dumps(record), json.dumps(enriched), time.time()),
    )
    conn.commit()
    conn.close()