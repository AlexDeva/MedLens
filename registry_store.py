import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path("medicine_registry_cache.db")


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS api_cache (
                cache_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS india_cdsco_fts USING fts5(
                molecule_name,
                brand_or_code,
                dosage_form,
                approval_status,
                source_url
            );
            """
        )


def cache_get(key: str) -> Any | None:
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT payload_json, expires_at FROM api_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
        if not row or row["expires_at"] < now_iso:
            return None
        return json.loads(row["payload_json"])


def cache_set(key: str, payload: Any, ttl_hours: int = 24) -> None:
    expires = (datetime.now(timezone.utc) + timedelta(hours=ttl_hours)).isoformat()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO api_cache (cache_key, payload_json, expires_at)
            VALUES (?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                payload_json = excluded.payload_json,
                expires_at = excluded.expires_at
            """,
            (key, json.dumps(payload), expires),
        )


def make_key(prefix: str, raw: str) -> str:
    digest = hashlib.sha256(raw.strip().lower().encode()).hexdigest()[:16]
    return f"{prefix}:{digest}"