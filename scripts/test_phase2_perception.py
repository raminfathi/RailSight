"""
RailSight — Phase 2 Verification Script.
Demonstrates:
  - Fast 960p processing + Foveated Horizon-ROI signal inference
  - Stabilized Ego-Track polynomial rail curves (no adjacent-track bleed!)
  - Temporal Persistence tracking (kills single-frame false positives!)
  - 1435mm monocular distance + live Tesla-style 2D Bird's-Eye View (BEV) Radar

Usage:
    python scripts/test_phase2_perception.py --video sample_data/cab_view.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.perception.onnx_engine import DualPerceptionPipeline
from app.perception.track_geometry import (
    FOULING_HALF_WIDTH_M,
    ON_RAIL_HALF_WIDTH_M,
    STANDARD_GAUGE_M,
    TrackGeometry,
    TrackGeometryAnalyzer,
)
from app.perception.tracker import TemporalTracker, TrackedObject


ZONE_COLORS_BGR = {
    "ON_RAIL": (30, 30, 255),        # Critical Red
    "FOULING_ZONE": (0, 195, 255),   # Warning Amber
    "OUTSIDE": (140, 140, 140),      # Ignored Grey
}

SIGNAL_COLORS_BGR = {
    "main_signal_stop": (0, 0, 255),
    "main_signal_caution": (0, 200, 255),
    "main_signal_proceed": (60, 220, 60),
    "adjacent_signal": (170, 170, 170),
    "mandatory_stop_sign": (0, 0, 255),
    "speed_restriction": (0, 140, 255),
    "speed_release": (200, 220, 0),
    "hazard_alert_sign": (0, 100, 255),
    "track_advisory_sign": (255, 200, 0),
    "wayside_info": (255, 180, 80),
}


def render_bev_radar(
    height: int,
    width: int,
    geometry: TrackGeometry,
    obstacles: list[TrackedObject],
    max_range_m: float = 160.0,
    lateral_span_m: float = 10.0,
) -> np.ndarray:
    """Render a sleek 2D Top-Down Bird's-Eye View (BEV) railway radar panel."""
    canvas = np.full((height, width, 3), (18, 22, 28), dtype=np.uint8)

    pad_top = 42
    pad_bot = 46
    usable_h = height - pad_top - pad_bot
    cx = width // 2
    px_per_m_x = (width - 36) / (2.0 * lateral_span_m)

    def m_to_px(lat_m: float, dist_m: float) -> tuple[int, int]:
        x = int(round(cx + lat_m * px_per_m_x))
        y = int(round((height - pad_bot) - (dist_m / max_range_m) * usable_h))
        return x, y

    # Header
    cv2.putText(
        canvas, "BEV RADAR (1435mm)", (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX, 0.56, (210, 230, 240), 1, cv2.LINE_AA
    )

    # Distance grid lines
    for d in (25, 50, 100, 150):
        _, gy = m_to_px(0.0, d)
        cv2.line(canvas, (10, gy), (width - 10, gy), (42, 48, 58), 1)
        cv2.putText(
            canvas, f"{d}m", (12, gy - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 135, 150), 1, cv2.LINE_AA
        )

    # Fouling corridor band (±2.35m)
    fx_l, y_top = m_to_px(-FOULING_HALF_WIDTH_M, max_range_m)
    fx_r, y_bot = m_to_px(FOULING_HALF_WIDTH_M, 0.0)
    cv2.rectangle(canvas, (fx_l, y_top), (fx_r, y_bot), (28, 34, 42), -1)
    cv2.line(canvas, (fx_l, y_top), (fx_l, y_bot), (55, 110, 130), 1)
    cv2.line(canvas, (fx_r, y_top), (fx_r, y_bot), (55, 110, 130), 1)

    # Standard gauge rails (±0.7175m)
    rx_l, _ = m_to_px(-STANDARD_GAUGE_M * 0.5, 0.0)
    rx_r, _ = m_to_px(STANDARD_GAUGE_M * 0.5, 0.0)
    rail_col = (180, 230, 255) if geometry.valid else (70, 70, 80)
    cv2.line(canvas, (rx_l, y_top), (rx_l, y_bot), rail_col, 2)
    cv2.line(canvas, (rx_r, y_top), (rx_r, y_bot), rail_col, 2)

    # Visible range marker
    if geometry.valid:
        vis_d = min(max_range_m, geometry.max_visible_distance_m)
        _, vy = m_to_px(0.0, vis_d)
        cv2.line(canvas, (rx_l - 8, vy), (rx_r + 8, vy), (80, 220, 140), 1)

    # Ego Locomotive icon at bottom
    tx1, ty1 = m_to_px(-1.45, 5.0)
    tx2, ty2 = m_to_px(1.45, -4.0)
    cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (220, 180, 50), -1)
    cv2.rectangle(canvas, (tx1, ty1), (tx2, ty2), (255, 255, 255), 1)
    cv2.putText(
        canvas, "EGO TRAIN", (cx - 34, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 210, 220), 1, cv2.LINE_AA
    )

    # Plot confirmed obstacles
    for obs in obstacles:
        if not obs.confirmed or obs.distance_m is None or obs.lateral_m is None:
            continue
        px, py = m_to_px(
            float(np.clip(obs.lateral_m, -lateral_span_m + 0.5, lateral_span_m - 0.5)),
            float(np.clip(obs.distance_m, 2.0, max_range_m - 2.0)),
        )
        color = ZONE_COLORS_BGR.get(obs.zone, (150, 150, 150))
        radius = 8 if obs.zone == "ON_RAIL" else 6
        cv2.circle(canvas, (px, py), radius, color, -1)
        cv2.circle(canvas, (px, py), radius + 2, (255, 255, 255), 1)
        tag = f"#{obs.track_id} {obs.distance_m:.0f}m"
        cv2.putText(
            canvas, tag, (min(width - 75, px + 10), py + 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA
        )

    return canvas


def draw_cab_hud(
    work_bgr: np.ndarray,
    geometry: TrackGeometry,
    obstacles: list[TrackedObject],
    signals: list[TrackedObject],
    eff_fps: float,
    seg_ms: float,
    sig_ms: float,
    show_outside: bool = False,
) -> np.ndarray:
    vis = work_bgr.copy()
    h, w = vis.shape[:2]

    # 1. Clean isolated ego-track & beside_Rail shading
    overlay = vis.copy()
    if np.any(geometry.clean_beside_mask):
        overlay[geometry.clean_beside_mask > 0] = (0, 175, 215)
    if np.any(geometry.clean_rail_mask):
        overlay[geometry.clean_rail_mask > 0] = (50, 180, 90)  # Green = clear ego track
    vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)

    # 2. Smooth EMA-stabilized rail edge polynomials
    if geometry.valid and len(geometry.left_curve_pts) >= 2:
        cv2.polylines(vis, [geometry.left_curve_pts], False, (80, 255, 160), 2, cv2.LINE_AA)
        cv2.polylines(vis, [geometry.right_curve_pts], False, (80, 255, 160), 2, cv2.LINE_AA)
        cv2.polylines(vis, [geometry.center_curve_pts], False, (200, 255, 220), 1, cv2.LINE_AA)

    # 3. Confirmed Tracked Obstacles (tentative false positives are hidden!)
    active_hazards = 0
    for obs in obstacles:
        if not obs.confirmed:
            continue
        if obs.zone == "OUTSIDE" and not show_outside:
            continue
        if obs.zone in ("ON_RAIL", "FOULING_ZONE"):
            active_hazards += 1

        x1, y1, x2, y2 = map(int, obs.bbox_xyxy)
        color = ZONE_COLORS_BGR[obs.zone]
        thickness = 3 if obs.zone == "ON_RAIL" else 2
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

        dist_str = f"{obs.distance_m:.1f}m" if obs.distance_m is not None else "--"
        label = f"#{obs.track_id} {obs.name} [{obs.zone}] {dist_str}"
        cv2.putText(
            vis, label, (x1, max(20, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA
        )

    # 4. Confirmed Signals & Wayside Signs
    for sig in signals:
        if not sig.confirmed:
            continue
        x1, y1, x2, y2 = map(int, sig.bbox_xyxy)
        color = SIGNAL_COLORS_BGR.get(sig.role, (255, 200, 100))
        prefix = "[NLine-IGN] " if sig.role == "adjacent_signal" else ""
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1 if prefix else 2)
        cv2.putText(
            vis, f"{prefix}{sig.name} {sig.confidence:.2f}", (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA
        )

    # 5. Top-left telemetry bar
    track_status = (
        f"LOCKED ({geometry.max_visible_distance_m:.0f}m)"
        if geometry.valid
        else "SEARCHING..."
    )
    lines = [
        f"RailSight Phase 2 | {eff_fps:.1f} FPS | Work: {w}x{h} | Track: {track_status}",
        f"Seg: {seg_ms:.0f}ms | Sig(ROI): {sig_ms:.0f}ms | Confirmed Hazards: {active_hazards}",
    ]
    cv2.rectangle(vis, (10, 10), (575, 68), (15, 18, 24), -1)
    for i, line in enumerate(lines):
        cv2.putText(
            vis, line, (20, 32 + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 242, 248), 1, cv2.LINE_AA
        )

    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="RailSight Phase 2 Perception & BEV Test")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--rail-model", type=Path, default=Path("models/rail_seg.onnx"))
    parser.add_argument("--signal-model", type=Path, default=Path("models/signals.onnx"))
    parser.add_argument("--seg-stride", type=int, default=2)
    parser.add_argument("--sig-stride", type=int, default=4)
    parser.add_argument("--work-width", type=int, default=960)
    parser.add_argument("--fov", type=float, default=60.0, help="Horizontal camera FOV in degrees")
    parser.add_argument("--obs-conf", type=float, default=0.52)
    parser.add_argument("--sig-conf", type=float, default=0.50)
    parser.add_argument("--min-hits", type=int, default=3, help="Frames needed to confirm obstacle")
    parser.add_argument("--show-outside", action="store_true", help="Also draw OUTSIDE obstacles")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    pipeline = DualPerceptionPipeline(
        rail_seg_path=args.rail_model,
        signals_path=args.signal_model,
        obstacle_conf=args.obs_conf,
        sig_conf=args.sig_conf,
        seg_stride=args.seg_stride,
        sig_stride=args.sig_stride,
        work_width=args.work_width,
        use_horizon_roi=True,
        threads=args.threads,
    )
    geom_analyzer = TrackGeometryAnalyzer(fov_deg=args.fov)
    obs_tracker = TemporalTracker(min_hits=args.min_hits, max_missed=4, same_role_only=True)
    sig_tracker = TemporalTracker(min_hits=2, max_missed=3, same_role_only=True)

    writer = None
    frame_idx = 0
    paused = False
    ema_fps = 0.0
    bev_w = 270

    tracked_obs: list[TrackedObject] = []
    tracked_sigs: list[TrackedObject] = []
    last_geom: TrackGeometry | None = None

    print("Controls: [SPACE]=Pause | [O]=Toggle OUTSIDE objects | [Q/ESC]=Quit")

    while True:
        if not paused:
            t0 = time.perf_counter()
            ok, src_frame = cap.read()
            if not ok:
                break

            work_bgr, res = pipeline.process_frame(src_frame, frame_idx)

            if res.ran_seg or last_geom is None:
                last_geom = geom_analyzer.analyze(res.seg.rail_mask, res.seg.beside_rail_mask)
                tracked_obs = obs_tracker.update(
                    res.seg.obstacles,
                    geometry=last_geom,
                    dt_sec=args.seg_stride / src_fps,
                )

            if res.ran_signals:
                tracked_sigs = sig_tracker.update(
                    res.signals.detections,
                    geometry=None,
                    dt_sec=args.sig_stride / src_fps,
                )

            dt = max(1e-6, time.perf_counter() - t0)
            ema_fps = (1.0 / dt) if ema_fps == 0 else (0.85 * ema_fps + 0.15 * (1.0 / dt))

            hud = draw_cab_hud(
                work_bgr,
                last_geom,
                tracked_obs,
                tracked_sigs,
                ema_fps,
                res.seg.latency_ms,
                res.signals.latency_ms,
                show_outside=args.show_outside,
            )
            bev = render_bev_radar(hud.shape[0], bev_w, last_geom, tracked_obs)
            combined = np.hstack([hud, bev])

            if args.save is not None:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(args.save), fourcc, src_fps, (combined.shape[1], combined.shape[0])
                    )
                writer.write(combined)

            cv2.imshow("RailSight - Phase 2 Perception + BEV Radar", combined)
            frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("o"):
            args.show_outside = not args.show_outside

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved Phase 2 preview to: {args.save}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()