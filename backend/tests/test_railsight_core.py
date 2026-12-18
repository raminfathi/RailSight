"""
RailSight — Core Automated Unit Tests (Zero external video/model dependencies).
Run with:
    python backend/tests/test_railsight_core.py
    # or: pytest backend/tests
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.perception.track_geometry import TrackGeometryAnalyzer
from app.perception.tracker import TrackedObject
from app.physics.braking import BrakingParams, compute_braking_physics
from app.physics.safety_fsm import SafetyFSM, VirtualHazard
from app.storage.event_store import EventStore
from app.weather_lab.generator import AdverseWeatherLab, WeatherConfig


def test_braking_physics_weather_and_gradient() -> None:
    dry = BrakingParams.from_profile("PASSENGER_EXPRESS")
    dry.adhesion_mu = WeatherConfig().compute_adhesion_mu()
    res_dry = compute_braking_physics(dry)

    snow_cfg = WeatherConfig(snow=0.9, fog=0.5)
    snow = BrakingParams.from_profile("PASSENGER_EXPRESS")
    snow.adhesion_mu = snow_cfg.compute_adhesion_mu()
    res_snow = compute_braking_physics(snow)

    assert res_snow.adhesion_limited is True
    assert res_snow.stopping_distance_m > res_dry.stopping_distance_m * 1.8

    downhill = BrakingParams.from_profile("FREIGHT_HEAVY")
    downhill.gradient_permille = -20.0
    level = BrakingParams.from_profile("FREIGHT_HEAVY")
    level.gradient_permille = 0.0
    assert compute_braking_physics(downhill).stopping_distance_m > compute_braking_physics(level).stopping_distance_m


def test_safety_fsm_spad_vs_nline_filtering() -> None:
    fsm = SafetyFSM(line_speed_limit_kmh=80.0, hold_seconds=0.0)
    braking = compute_braking_physics(BrakingParams(speed_kmh=60.0))

    # Neighboring-track RED signal MUST NOT trigger false emergency braking!
    red_nline = TrackedObject(
        track_id=1, class_id=5, name="red_nline", role="adjacent_signal",
        confidence=0.85, bbox_xyxy=(400, 100, 420, 140), hits=3, confirmed=True,
    )
    a1 = fsm.evaluate(braking, obstacles=[], signals=[red_nline], now_s=10.0)
    assert a1.level == "CLEAR"
    assert "red_nline" in a1.ignored_nline_signals

    # Main-line RED signal MUST trigger SPAD Emergency Brake!
    red_main = TrackedObject(
        track_id=2, class_id=9, name="red_signal", role="main_signal_stop",
        confidence=0.88, bbox_xyxy=(280, 100, 300, 140), hits=3, confirmed=True,
    )
    a2 = fsm.evaluate(braking, obstacles=[], signals=[red_main], now_s=12.0)
    assert a2.level == "EMERGENCY_BRAKE"
    assert a2.trigger_type == "SIGNAL_SPAD"


def test_safety_fsm_virtual_hazard_escalation() -> None:
    fsm = SafetyFSM(line_speed_limit_kmh=80.0, hold_seconds=0.0)
    braking = compute_braking_physics(BrakingParams.from_profile("URBAN_TRAM"))  # ~50-65m S_stop

    vh_close = VirtualHazard(active=True, zone="ON_RAIL", distance_m=30.0)
    res = fsm.evaluate(braking, obstacles=[], signals=[], virtual_hazard=vh_close, now_s=20.0)
    assert res.level == "EMERGENCY_BRAKE"
    assert res.ttc_s is not None and res.ttc_s > 0


def test_track_geometry_1435mm_monocular_depth() -> None:
    h, w = 540, 960
    rail_mask = np.zeros((h, w), dtype=np.uint8)
    beside_mask = np.zeros((h, w), dtype=np.uint8)

    # Synthetic linear-perspective track: width=24px at y=200 (~49.7m), width=320px at y=535
    pts_rail = np.array([[480 - 12, 200], [480 + 12, 200], [480 + 160, 535], [480 - 160, 535]], dtype=np.int32)
    pts_beside = np.array([[480 - 30, 200], [480 + 30, 200], [480 + 280, 535], [480 - 280, 535]], dtype=np.int32)
    cv2.fillPoly(beside_mask, [pts_beside], 255)
    cv2.fillPoly(rail_mask, [pts_rail], 255)

    analyzer = TrackGeometryAnalyzer(fov_deg=60.0)
    geom = analyzer.analyze(rail_mask, beside_mask)
    assert geom.valid is True

    dist_m, lat_m, _ = geom.estimate_point_metric(480.0, 200.0)
    assert dist_m is not None and 42.0 <= dist_m <= 58.0
    assert lat_m is not None and abs(lat_m) < 0.25

    zone_on, *_ = geom.classify_obstacle_zone((455, 250, 505, 320))
    zone_out, *_ = geom.classify_obstacle_zone((820, 250, 910, 320))
    assert zone_on == "ON_RAIL"
    assert zone_out == "OUTSIDE"


def test_weather_lab_and_event_store() -> None:
    lab = AdverseWeatherLab()
    dummy = np.full((360, 640, 3), 120, dtype=np.uint8)
    cfg = WeatherConfig(fog=0.5, rain=0.6, snow=0.2, dust=0.3, vibration=0.4, low_light=0.5)
    degraded = lab.apply(dummy, cfg, frame_index=5)
    assert degraded.shape == dummy.shape
    assert degraded.dtype == np.uint8
    assert cfg.severity_pct > 40.0

    with tempfile.TemporaryDirectory() as tmp:
        store = EventStore(db_path=Path(tmp) / "test.db", snapshots_dir=Path(tmp) / "snaps", cooldown_s=0.0)
        fsm = SafetyFSM(hold_seconds=0.0)
        braking = compute_braking_physics(BrakingParams(speed_kmh=50.0))
        assessment = fsm.evaluate(braking, [], [], virtual_hazard=VirtualHazard(active=True, distance_m=20.0), now_s=1.0)
        row_id = store.maybe_record(10, assessment, braking, cfg.severity_pct, annotated_frame_bgr=degraded)
        assert row_id is not None
        rows = store.list_recent(limit=5)
        assert len(rows) == 1
        assert rows[0]["severity"] == "EMERGENCY_BRAKE"
        assert (Path(tmp) / "snaps" / rows[0]["snapshot_file"]).exists()


if __name__ == "__main__":
    for fn in (
        test_braking_physics_weather_and_gradient,
        test_safety_fsm_spad_vs_nline_filtering,
        test_safety_fsm_virtual_hazard_escalation,
        test_track_geometry_1435mm_monocular_depth,
        test_weather_lab_and_event_store,
    ):
        fn()
        print(f"  [PASS] {fn.__name__}")
    print("\nAll RailSight core unit tests passed!")