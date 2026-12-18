"""
RailSight — Phase 1: Export YOLOv8/v11 .pt weights to ONNX and benchmark CPU inference.
Usage:
    python scripts/export_onnx.py --weights path/to/your_rail_seg.pt --imgsz 640 --out models/rail_seg.onnx
    # (Optional faster CPU variant)
    python scripts/export_onnx.py --weights path/to/your_rail_seg.pt --imgsz 512 --out models/rail_seg_512.onnx
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


# Clean display names & semantic roles for RailSight perception engine
CANONICAL_NAME_MAP = {
    # --- Model 1: Rail & Obstacle Segmentation (8 classes) ---
    "Rail": ("rail", "track_primary"),
    "beside_Rail": ("beside_rail", "track_buffer"),
    "Obsticle_OC": ("obstacle", "hazard"),
    "pepole": ("person", "hazard"),
    "Train": ("train", "hazard"),
    "Animal": ("animal", "hazard"),
    "Vehicle": ("vehicle", "hazard"),
    "Motor_Bicycle": ("motorcycle_bicycle", "hazard"),

    # --- Model 2: Signals & Wayside Signs Detection (24 classes) ---
    # Main-line signals (affect our train's Safety FSM)
    "Red_Signal": ("red_signal", "main_signal_stop"),
    "Yellow_Signal": ("yellow_signal", "main_signal_caution"),
    "2_Yellow_signal": ("double_yellow_signal", "main_signal_caution"),
    "Green_Signal": ("green_signal", "main_signal_proceed"),
    "Simaphor_Signal": ("semaphore_signal", "main_signal_caution"),
    "Non_Color_Signal": ("dark_signal", "main_signal_caution"),  # Failed/unlit signal -> caution in railway rules!

    # Neighboring-line signals (displayed on HUD, ignored by Safety FSM -> prevents false braking!)
    "Red_NLine": ("red_nline", "adjacent_signal"),
    "Yellow_NLine": ("yellow_nline", "adjacent_signal"),
    "2_Yellow_NLine": ("double_yellow_nline", "adjacent_signal"),
    "Green_NLine": ("green_nline", "adjacent_signal"),

    # Back-facing signals/signs (ignored for current travel direction)
    "behind_Signal": ("behind_signal", "ignored_backside"),
    "behind the sign": ("behind_sign", "ignored_backside"),

    # Wayside operational & safety signs
    "Stop sign": ("stop_sign", "mandatory_stop_sign"),
    "reduce speed sign": ("reduce_speed_sign", "speed_restriction"),
    "Approaching the place of deceleration": ("approach_deceleration_sign", "speed_restriction"),
    "Speed limit removal": ("speed_limit_removal", "speed_release"),
    "worker in line": ("worker_on_track", "hazard_alert_sign"),
    "intersection of rail lines and roads": ("level_crossing_sign", "hazard_alert_sign"),
    "Curve sign": ("curve_sign", "track_advisory_sign"),
    "Slope sign": ("slope_sign", "track_advisory_sign"),
    "Approaching_the_station_sign": ("approaching_station_sign", "wayside_info"),
    "Station_area_sign": ("station_area_sign", "wayside_info"),
    "degage sign": ("degage_clearance_sign", "wayside_info"),
    "Odometer sign": ("kilometer_post", "wayside_info"),
}

def benchmark_onnx(onnx_path: Path, imgsz: int, runs: int = 30, threads: int | None = None) -> dict:
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads is not None and threads > 0:
        sess_opts.intra_op_num_threads = threads

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    inputs = session.get_inputs()
    outputs = session.get_outputs()

    input_name = inputs[0].name
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)

    print("\n--- ONNX Tensor Specs ---")
    for inp in inputs:
        print(f"  Input : {inp.name} | shape={inp.shape} | type={inp.type}")
    for out in outputs:
        print(f"  Output: {out.name} | shape={out.shape} | type={out.type}")

    # Warmup
    for _ in range(5):
        session.run(None, {input_name: dummy})

    # Timed runs
    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    stats = {
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(float(1000.0 / arr.mean()), 2),
        "cpu_threads": threads or os.cpu_count(),
    }

    print("\n--- CPU Benchmark (ONNX Runtime) ---")
    print(f"  Mean latency : {stats['mean_ms']} ms")
    print(f"  P50 / P95    : {stats['p50_ms']} ms / {stats['p95_ms']} ms")
    print(f"  Est. FPS     : {stats['fps']} FPS (CPU only)")

    return {
        "inputs": [{"name": i.name, "shape": i.shape} for i in inputs],
        "outputs": [{"name": o.name, "shape": o.shape} for o in outputs],
        "benchmark": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO model to ONNX for RailSight")
    parser.add_argument("--weights", type=Path, required=True, help="Path to .pt model file")
    parser.add_argument("--out", type=Path, default=Path("models/rail_seg.onnx"), help="Output .onnx path")
    parser.add_argument("--imgsz", type=int, default=640, help="Square inference image size (e.g., 640 or 512)")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version")
    parser.add_argument("--runs", type=int, default=30, help="Number of CPU benchmark runs")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = ORT default)")
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    args.out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Loading PyTorch weights: {args.weights}")
    model = YOLO(str(args.weights))
    task = getattr(model, "task", "unknown")
    raw_names: dict[int, str] = model.names
    print(f"      Task={task} | Classes({len(raw_names)}): {raw_names}")

    print(f"[2/3] Exporting to ONNX (imgsz={args.imgsz}, opset={args.opset})...")
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=True,
            dynamic=False,
        )
    )
    shutil.move(str(exported_path), str(args.out))
    print(f"      Saved ONNX model to: {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")

    print("[3/3] Benchmarking on CPU with onnxruntime...")
    bench_info = benchmark_onnx(
        args.out,
        imgsz=args.imgsz,
        runs=args.runs,
        threads=args.threads if args.threads > 0 else None,
    )

    # Save metadata JSON so runtime backend doesn't need PyTorch/Ultralytics at all
    classes_meta = {}
    for cid, raw_name in raw_names.items():
        clean_name, role = CANONICAL_NAME_MAP.get(raw_name, (raw_name.lower(), "other"))
        classes_meta[str(cid)] = {
            "raw_name": raw_name,
            "name": clean_name,
            "role": role,
        }

    meta = {
        "model_file": args.out.name,
        "task": task,
        "imgsz": args.imgsz,
        "classes": classes_meta,
        "onnx_io": {
            "inputs": bench_info["inputs"],
            "outputs": bench_info["outputs"],
        },
        "cpu_benchmark": bench_info["benchmark"],
    }
    meta_path = args.out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved metadata to: {meta_path}")


if __name__ == "__main__":
    main()