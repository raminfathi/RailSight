"""
RailSight — Phase 3: SQLite Black-Box Event Recorder & Hazard Snapshot Archiver.
Logs WARNING and EMERGENCY_BRAKE incidents with cooldown protection and annotated JPEG snapshots.
"""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2
import numpy as np

from ..physics.braking import BrakingResult
from ..physics.safety_fsm import SafetyAssessment


class EventStore:
    """Thread-safe SQLite incident black-box logger with automatic snapshot capture."""

    def __init__(
        self,
        db_path: Path = Path("data/railsight_events.db"),
        snapshots_dir: Path = Path("data/snapshots"),
        cooldown_s: float = 4.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.snapshots_dir = Path(snapshots_dir)
        self.cooldown_s = cooldown_s

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._last_logged_ts: float = 0.0
        self._last_logged_level: str = "CLEAR"
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    severity TEXT NOT NULL,
                    trigger_type TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    speed_kmh REAL NOT NULL,
                    permitted_speed_kmh REAL NOT NULL,
                    stopping_distance_m REAL NOT NULL,
                    hazard_distance_m REAL,
                    ttc_s REAL,
                    adhesion_mu REAL NOT NULL,
                    weather_severity_pct REAL NOT NULL,
                    snapshot_file TEXT
                )
                """
            )

    def maybe_record(
        self,
        frame_index: int,
        assessment: SafetyAssessment,
        braking: BrakingResult,
        weather_severity_pct: float,
        annotated_frame_bgr: Optional[np.ndarray] = None,
    ) -> Optional[int]:
        """Record incident if severity is WARNING/EMERGENCY_BRAKE and cooldown elapsed."""
        if assessment.level == "CLEAR":
            self._last_logged_level = "CLEAR"
            return None

        now = time.monotonic()
        escalated = (
            assessment.level == "EMERGENCY_BRAKE"
            and self._last_logged_level != "EMERGENCY_BRAKE"
        )
        if not escalated and (now - self._last_logged_ts) < self.cooldown_s:
            return None

        utc_now = datetime.now(timezone.utc)
        ts_iso = utc_now.strftime("%Y-%m-%dT%H:%M:%SZ")
        snap_name: Optional[str] = None

        if annotated_frame_bgr is not None:
            snap_name = f"incident_{utc_now.strftime('%Y%m%d_%H%M%S')}_f{frame_index}_{assessment.level}.jpg"
            cv2.imwrite(
                str(self.snapshots_dir / snap_name),
                annotated_frame_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, 85],
            )

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO incidents (
                    timestamp_utc, frame_index, severity, trigger_type, reason,
                    speed_kmh, permitted_speed_kmh, stopping_distance_m,
                    hazard_distance_m, ttc_s, adhesion_mu, weather_severity_pct, snapshot_file
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_iso,
                    frame_index,
                    assessment.level,
                    assessment.trigger_type,
                    assessment.reason,
                    braking.speed_kmh,
                    assessment.permitted_speed_kmh,
                    braking.stopping_distance_m,
                    assessment.nearest_hazard_dist_m,
                    assessment.ttc_s,
                    braking.adhesion_mu,
                    round(weather_severity_pct, 1),
                    snap_name,
                ),
            )
            row_id = int(cur.lastrowid)

        self._last_logged_ts = now
        self._last_logged_level = assessment.level
        return row_id

    def list_recent(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM incidents ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_all(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM incidents")