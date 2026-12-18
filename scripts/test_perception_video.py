"""
RailSight — Phase 1B Verification Script.
Tests BOTH ONNX models live on a Cab-View video (CPU only, zero PyTorch).

Usage:
    python scripts/test_perception_video.py --video sample_data/cab_view.mp4
    # With CPU-friendly interleaving & saving output preview:
    python scripts/test_perception_video.py --video sample_data/cab_view.mp4 --seg-stride 2 --sig-stride 4 --save preview.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Allow importing from backend/
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.perception.onnx_engine import DualPerceptionPipeline
from app.perception.schemas import FramePerception


ROLE_COLORS_BGR = {
    "hazard": (0, 60, 255),             # Bright Red-Orange
    "main_signal_stop": (0, 0, 255),    # Pure Red (Main Line STOP!)
    "main_signal_caution": (0, 200, 255),  # Amber Yellow
    "main_signal_proceed": (60, 220, 60),  # Green
    "adjacent_signal": (180, 180, 180), # Muted Grey (NLine - Ignored by Safety FSM)
    "mandatory_stop_sign": (0, 0, 255),
    "speed_restriction": (0, 140, 255),
    "speed_release": (200, 220, 0),
    "hazard_alert_sign": (0, 100, 255),
    "track_advisory_sign": (255, 200, 0),
    "wayside_info": (255, 180, 80),
}


def draw_overlay(frame: np.ndarray, res: FramePerception, eff_fps: float) -> np.ndarray:
    vis = frame.copy()

    # 1. Draw translucent Rail (Red) and beside_Rail (Yellow) masks
    overlay = vis.copy()
    if np.any(res.seg.beside_rail_mask):
        overlay[res.seg.beside_rail_mask > 0] = (0, 200, 210)  # Yellow-amber
    if np.any(res.seg.rail_mask):
        overlay[res.seg.rail_mask > 0] = (40, 40, 220)         # Red
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)

    # 2. Draw Obstacles
    for det in res.seg.obstacles:
        x1, y1, x2, y2 = map(int, det.bbox_xyxy)
        color = ROLE_COLORS_BGR.get(det.role, (0, 120, 255))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{det.name} {det.confidence:.2f}"
        cv2.putText(
            vis, label, (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
        )

    # 3. Draw Signals & Wayside Signs (skip back-facing signs)
    for det in res.signals.detections:
        if det.role == "ignored_backside":
            continue
        x1, y1, x2, y2 = map(int, det.bbox_xyxy)
        color = ROLE_COLORS_BGR.get(det.role, (255, 200, 100))
        thickness = 1 if det.role == "adjacent_signal" else 2
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        tag = f"[NLine] {det.name}" if det.role == "adjacent_signal" else det.name
        label = f"{tag} {det.confidence:.2f}"
        cv2.putText(
            vis, label, (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA
        )

    # 4. Compact HUD status bar
    hud_lines = [
        f"RailSight Phase 1B | Loop: {eff_fps:.1f} FPS | Frame: {res.frame_index}",
        f"RailSeg: {res.seg.latency_ms:.0f}ms (rail={res.seg.rail_conf:.2f}, obs={len(res.seg.obstacles)})",
        f"Signals: {res.signals.latency_ms:.0f}ms (count={len(res.signals.detections)})",
    ]
    cv2.rectangle(vis, (10, 10), (500, 92), (15, 18, 24), -1)
    for i, line in enumerate(hud_lines):
        cv2.putText(
            vis, line, (20, 34 + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 240, 245), 1, cv2.LINE_AA
        )
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Test RailSight dual ONNX pipeline on video")
    parser.add_argument("--video", type=Path, required=True, help="Path to cab-view video")
    parser.add_argument("--rail-model", type=Path, default=Path("models/rail_seg.onnx"))
    parser.add_argument("--signal-model", type=Path, default=Path("models/signals.onnx"))
    parser.add_argument("--seg-stride", type=int, default=2, help="Run rail_seg every N frames")
    parser.add_argument("--sig-stride", type=int, default=4, help="Run signals every N frames")
    parser.add_argument("--threads", type=int, default=4, help="ONNX CPU threads (4 for i7-4800MQ)")
    parser.add_argument("--max-width", type=int, default=960, help="Resize display width for smoother preview")
    parser.add_argument("--save", type=Path, default=None, help="Optional output video path")
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Opened video: {args.video} ({src_w}x{src_h} @ {src_fps:.1f} FPS)")

    pipeline = DualPerceptionPipeline(
        rail_seg_path=args.rail_model,
        signals_path=args.signal_model,
        seg_stride=args.seg_stride,
        sig_stride=args.sig_stride,
        threads=args.threads,
    )

    writer = None
    if args.save is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.save), fourcc, src_fps, (src_w, src_h))

    frame_idx = 0
    paused = False
    ema_fps = 0.0
    print("Press [SPACE] to pause/resume, [Q] or [ESC] to quit.")

    while True:
        if not paused:
            t_loop = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            res = pipeline.process_frame(frame, frame_idx)
            dt = max(1e-6, time.perf_counter() - t_loop)
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0 else (0.85 * ema_fps + 0.15 * inst_fps)

            vis = draw_overlay(frame, res, ema_fps)
            if writer is not None:
                writer.write(vis)

            # Resize only for display window if video is 1080p/4K
            disp = vis
            if args.max_width > 0 and vis.shape[1] > args.max_width:
                ratio = args.max_width / vis.shape[1]
                disp = cv2.resize(vis, (args.max_width, int(vis.shape[0] * ratio)))

            cv2.imshow("RailSight - Phase 1B Dual ONNX Test", disp)
            frame_idx += 1

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved preview video to: {args.save}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()