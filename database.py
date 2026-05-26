"""
SQLite persistence for sensor events, fusion outputs, and ADAS alerts.
"""

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from config import DATA_DIR, DB_PATH


def _ensure_data_dir() -> None:
    """Create data directory if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    """
    Context manager yielding a SQLite connection with row factory.

    Args:
        db_path: Optional override for database file path.

    Yields:
        sqlite3.Connection with Row factory enabled.
    """
    _ensure_data_dir()
    path = db_path or DB_PATH
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_database(db_path: Optional[Path] = None) -> None:
    """
    Initialize schema for sensor readings and alerts.

    Args:
        db_path: Optional database path override.
    """
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                scenario TEXT,
                started_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sensor_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                scenario TEXT,
                speed_kmh REAL,
                radar_distance_m REAL,
                ultrasonic_distance_m REAL,
                fused_distance_m REAL,
                fusion_confidence REAL,
                lane_offset_m REAL,
                object_detected INTEGER,
                blind_spot_object INTEGER,
                rear_object_angle_deg REAL,
                radar_failed INTEGER,
                ultrasonic_failed INTEGER,
                camera_failed INTEGER,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                severity TEXT,
                message TEXT,
                ttc_s REAL,
                lane_offset_m REAL,
                speed_kmh REAL,
                distance_m REAL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            );

            CREATE INDEX IF NOT EXISTS idx_sensor_session
                ON sensor_events(session_id);
            CREATE INDEX IF NOT EXISTS idx_alerts_session
                ON alerts(session_id);
            """
        )


def create_session(scenario: str, db_path: Optional[Path] = None) -> str:
    """
    Register a new monitoring session.

    Args:
        scenario: Test scenario name (highway, city, parking).
        db_path: Optional database path.

    Returns:
        New session UUID string.
    """
    session_id = str(uuid.uuid4())
    started_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO sessions (session_id, scenario, started_at) VALUES (?, ?, ?)",
            (session_id, scenario, started_at),
        )
    return session_id


def log_sensor_event(
    session_id: str,
    payload: Dict[str, Any],
    db_path: Optional[Path] = None,
) -> None:
    """
    Persist one fused sensor sample.

    Args:
        session_id: Active session identifier.
        payload: Dict with sensor and fusion fields.
        db_path: Optional database path.
    """
    ts = payload.get("timestamp") or datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO sensor_events (
                session_id, timestamp, scenario, speed_kmh,
                radar_distance_m, ultrasonic_distance_m, fused_distance_m,
                fusion_confidence, lane_offset_m, object_detected,
                blind_spot_object, rear_object_angle_deg,
                radar_failed, ultrasonic_failed, camera_failed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                ts,
                payload.get("scenario"),
                payload.get("speed_kmh"),
                payload.get("radar_distance_m"),
                payload.get("ultrasonic_distance_m"),
                payload.get("fused_distance_m"),
                payload.get("fusion_confidence"),
                payload.get("lane_offset_m"),
                int(bool(payload.get("object_detected"))),
                int(bool(payload.get("blind_spot_object"))),
                payload.get("rear_object_angle_deg"),
                int(bool(payload.get("radar_failed"))),
                int(bool(payload.get("ultrasonic_failed"))),
                int(bool(payload.get("camera_failed"))),
            ),
        )


def log_alert(
    session_id: str,
    alert_type: str,
    message: str,
    severity: str = "warning",
    extra: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> None:
    """
    Persist an ADAS alert event.

    Args:
        session_id: Active session identifier.
        alert_type: FCW, LDW, BSD, EBA, etc.
        message: Human-readable description.
        severity: info | warning | critical.
        extra: Optional metadata (ttc, lane_offset, speed, distance).
        db_path: Optional database path.
    """
    extra = extra or {}
    ts = extra.get("timestamp") or datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO alerts (
                session_id, timestamp, alert_type, severity, message,
                ttc_s, lane_offset_m, speed_kmh, distance_m
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                ts,
                alert_type,
                severity,
                message,
                extra.get("ttc_s"),
                extra.get("lane_offset_m"),
                extra.get("speed_kmh"),
                extra.get("distance_m"),
            ),
        )


def fetch_recent_sensor_events(
    session_id: str,
    limit: int = 200,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Load recent sensor rows for dashboard plotting.

    Args:
        session_id: Session to query.
        limit: Max rows (newest first).
        db_path: Optional database path.

    Returns:
        List of row dicts ordered chronologically.
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM sensor_events
            WHERE session_id = ?
            ORDER BY id DESC LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    result = [dict(r) for r in reversed(rows)]
    return result


def fetch_alerts(
    session_id: str,
    limit: int = 50,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Load recent alerts for a session.

    Args:
        session_id: Session to query.
        limit: Max alert rows.
        db_path: Optional database path.

    Returns:
        List of alert dicts, newest first.
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM alerts
            WHERE session_id = ?
            ORDER BY id DESC LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]
