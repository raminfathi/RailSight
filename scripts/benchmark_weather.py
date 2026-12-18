"""
RailSight — Automated TRR 2026 Adverse Weather Stress-Test Benchmark.
Evaluates RailSegONNX + 1435mm TrackGeometry across all videos in sample_data/
under 5 adverse weather modes x 5 severity levels, and generates:
  1. Publication-grade dark-theme chart -> docs/assets/trr_weather_benchmark.png
  2. Reproducible CSV metrics table     -> docs/trr_benchmark_results.csv
  3. Ready-to-paste GitHub Markdown summary table in terminal.

Usage:
    python scripts/benchmark_weather.py --frames-per-video 6 --threads 4
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit("Please install matplotlib first: pip install matplotlib") from exc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.perception.onnx_engine import RailSegONNX
from app.perception.track_geometry import TrackGeometryAnalyzer
from app.physics.braking import BrakingParams, compute_braking_physics
from app.weather_lab.generator import AdverseWeatherLab, WeatherConfig


VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}

WEATHER_MODES = [
    ("fog", "Depth Fog", "#cbd5e1"),
    ("rain", "Heavy Rain", "#38bdf8"),
    ("snow", "Blizzard / Ice", "#22d3ee"),
    ("dust", "Iranian Sandstorm", "#f59e0b"),
    ("low_light", "Tunnel / Low-Light", "#a78bfa"),
]
SEVERITIES = [0.0, 0.25, 0.50, 0.75, 1.0]


def sample_frames_from_videos(sample_dir: Path, frames_per_video: int, work_width: int = 960) -> list[tuple[str, np.ndarray]]:
    videos = sorted(p for p in sample_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        raise RuntimeError(f"No videos found in {sample_dir}")

    samples: list[tuple[str, np.ndarray]] = []
    for vp in videos:
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total < frames_per_video:
            indices = list(range(max(1, total)))
        else:
            # Sample evenly between 10% and 90% of each video
            indices = np.linspace(int(total * 0.10), int(total * 0.90), frames_per_video, dtype=int).tolist()

        loaded = 0
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if w > work_width:
                scale = work_width / float(w)
                frame = cv2.resize(frame, (work_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
            samples.append((vp.name, frame))
            loaded += 1
        cap.release()
        print(f"  Loaded {loaded} benchmark frames from {vp.name}")
    return samples


def plot_benchmark_chart(results: list[dict], out_path: Path, num_videos: int, num_frames: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "figure.facecolor": "#071525",
        "axes.facecolor": "#0a1c30",
        "axes.edgecolor": "#1e3a5f",
        "axes.labelcolor": "#cbd5e1",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#e2e8f0",
        "grid.color": "#162d47",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=170)
    fig.suptitle(
        f"RailSight TRR 2026 Adverse Weather Stress-Test ({num_videos} Cab-View Clips · {num_frames} Real Frames)",
        fontsize=13,
        fontweight="bold",
        color="#f8fafc",
        y=0.97,
    )

    # Panel 1: Rail Detection Confidence vs Weather Severity
    for key, label, color in WEATHER_MODES:
        rows = sorted([r for r in results if r["weather_mode"] == key], key=lambda x: x["severity_pct"])
        xs = [r["severity_pct"] for r in rows]
        ys = [r["mean_rail_conf_pct"] for r in rows]
        ax1.plot(xs, ys, marker="o", linewidth=2.3, markersize=6, label=label, color=color)

    ax1.set_title("Perception Robustness: Rail Segmentation Confidence", fontsize=10.5, pad=10, color="#7dd3fc")
    ax1.set_xlabel("Weather Degradation Severity (%)")
    ax1.set_ylabel("Mean Rail Confidence (%)")
    ax1.set_ylim(0, 105)
    ax1.set_xlim(-3, 103)
    ax1.grid(True, linestyle="--", alpha=0.7)
    ax1.legend(facecolor="#08182b", edgecolor="#1e3a5f", fontsize=8.5, loc="lower left")

    # Panel 2: Compounding Vision + Braking Risk at 75% Severity (100 km/h Passenger Express)
    sev75 = [r for r in results if r["severity_pct"] == 75]
    # Add Dry baseline at front
    dry_row = next((r for r in results if r["severity_pct"] == 0), None)
    bar_items = ([("Clear Dry", dry_row, "#10b981")] if dry_row else []) + [
        (label, next(r for r in sev75 if r["weather_mode"] == key), color)
        for key, label, color in WEATHER_MODES
    ]

    labels = [b[0] for b in bar_items]
    stops = [b[1]["stopping_distance_100kmh_m"] for b in bar_items]
    locks = [b[1]["track_lock_pct"] for b in bar_items]
    colors = [b[2] for b in bar_items]

    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, stops, width=0.52, color=colors, alpha=0.82, edgecolor="#e2e8f0", linewidth=0.7)
    ax2.set_title("Coupled Vision + UIC Braking Risk @ 75% Severity (100 km/h)", fontsize=10.5, pad=10, color="#fbbf24")
    ax2.set_ylabel("Stopping Distance S_stop (m)", color="#fbbf24")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.6)
    ax2.set_ylim(0, max(stops) * 1.22)

    for bar, s_val in zip(bars, stops):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            s_val + max(stops) * 0.025,
            f"{s_val:.0f}m",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#f8fafc",
        )

    # Secondary axis: Track Lock Rate (%)
    ax2b = ax2.twinx()
    ax2b.plot(x_pos, locks, color="#34d399", marker="D", linewidth=2.0, markersize=5.5, linestyle="--", label="Track Lock (%)")
    ax2b.set_ylabel("Ego-Track Lock Rate (%)", color="#34d399")
    ax2b.set_ylim(0, 115)
    ax2b.spines["right"].set_color("#34d399")
    ax2b.tick_params(axis="y", colors="#34d399")

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.text(
        0.5,
        0.01,
        "RailSight · Based on TRR/SAGE (2026) DOI: 10.1177/03611981261448537 · CPU-Only ONNX Runtime Benchmark",
        ha="center",
        fontsize=8,
        color="#64748b",
    )
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    print(f"\nSaved publication benchmark chart -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RailSight TRR 2026 multi-clip weather benchmark")
    parser.add_argument("--sample-dir", type=Path, default=ROOT / "sample_data")
    parser.add_argument("--rail-model", type=Path, default=ROOT / "models" / "rail_seg.onnx")
    parser.add_argument("--frames-per-video", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chart-out", type=Path, default=ROOT / "docs" / "assets" / "trr_weather_benchmark.png")
    parser.add_argument("--csv-out", type=Path, default=ROOT / "docs" / "trr_benchmark_results.csv")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("[1/3] Sampling frames from sample_data/ videos...")
    samples = sample_frames_from_videos(args.sample_dir, args.frames_per_video)
    num_videos = len({name for name, _ in samples})
    print(f"      Total sampled frames: {len(samples)} across {num_videos} videos.\n")

    print("[2/3] Running CPU ONNX perception + UIC braking evaluation...")
    seg_model = RailSegONNX(args.rail_model, track_conf=0.40, obstacle_conf=0.52, threads=args.threads)
    geom_analyzer = TrackGeometryAnalyzer(fov_deg=60.0)
    weather_lab = AdverseWeatherLab()

    def eval_condition(cfg: WeatherConfig) -> tuple[float, float, float, float]:
        confs: list[float] = []
        locks = 0
        vis_ranges: list[float] = []
        latencies: list[float] = []

        for idx, (_, frame) in enumerate(samples):
            degraded = weather_lab.apply(frame, cfg, frame_index=idx)
            seg_out = seg_model.infer(degraded)
            geom_analyzer.reset()  # Independent per-frame evaluation (no cross-clip EMA bleed)
            geom = geom_analyzer.analyze(seg_out.rail_mask, seg_out.beside_rail_mask)
            confs.append(seg_out.rail_conf * 100.0)
            latencies.append(seg_out.latency_ms)
            if geom.valid:
                locks += 1
                vis_ranges.append(geom.max_visible_distance_m)

        mean_conf = round(float(np.mean(confs)), 1)
        lock_pct = round(100.0 * locks / max(1, len(samples)), 1)
        mean_vis = round(float(np.mean(vis_ranges)), 1) if vis_ranges else 0.0
        mean_ms = round(float(np.mean(latencies)), 1)
        return mean_conf, lock_pct, mean_vis, mean_ms

    # Compute Clear Dry baseline once
    clear_cfg = WeatherConfig()
    base_conf, base_lock, base_vis, base_ms = eval_condition(clear_cfg)
    base_params = BrakingParams.from_profile("PASSENGER_EXPRESS")
    base_params.adhesion_mu = clear_cfg.compute_adhesion_mu()
    base_stop = compute_braking_physics(base_params).stopping_distance_m
    print(f"  [Baseline 0%] RailConf={base_conf}% | TrackLock={base_lock}% | S_stop(100km/h)={base_stop}m | {base_ms}ms")

    results: list[dict] = []
    for key, label, _ in WEATHER_MODES:
        for sev in SEVERITIES:
            sev_pct = int(round(sev * 100))
            if sev == 0.0:
                mean_conf, lock_pct, mean_vis, mean_ms = base_conf, base_lock, base_vis, base_ms
                mu = clear_cfg.compute_adhesion_mu()
                s_stop = base_stop
            else:
                cfg = WeatherConfig(**{key: sev})
                mean_conf, lock_pct, mean_vis, mean_ms = eval_condition(cfg)
                p = BrakingParams.from_profile("PASSENGER_EXPRESS")
                mu = cfg.compute_adhesion_mu()
                p.adhesion_mu = mu
                s_stop = compute_braking_physics(p).stopping_distance_m
                print(
                    f"  [{label:<18} {sev_pct:3d}%] RailConf={mean_conf:5.1f}% | "
                    f"TrackLock={lock_pct:5.1f}% | mu={mu:.3f} | S_stop={s_stop:6.1f}m"
                )

            results.append({
                "weather_mode": key,
                "weather_label": label,
                "severity_pct": sev_pct,
                "mean_rail_conf_pct": mean_conf,
                "track_lock_pct": lock_pct,
                "mean_visible_range_m": mean_vis,
                "adhesion_mu": mu,
                "stopping_distance_100kmh_m": s_stop,
                "mean_seg_latency_ms": mean_ms,
            })

    # Write CSV
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved CSV results -> {args.csv_out}")

    print("[3/3] Generating dark-theme publication benchmark chart...")
    plot_benchmark_chart(results, args.chart_out, num_videos=num_videos, num_frames=len(samples))

    # Print ready-to-paste GitHub Markdown summary table (@ 75% severity vs Clear)
    print("\n--- Ready-to-Paste GitHub README Markdown Table (@ 75% Severity, 100 km/h Passenger) ---")
    print("| Condition | Rail Conf. (%) | Ego-Track Lock (%) | Rail Adhesion (μ) | S_stop @ 100 km/h |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    print(f"| **Clear Dry (Baseline)** | {base_conf:.1f}% | {base_lock:.1f}% | {clear_cfg.compute_adhesion_mu():.2f} | **{base_stop:.0f} m** |")
    for key, label, _ in WEATHER_MODES:
        r = next(x for x in results if x["weather_mode"] == key and x["severity_pct"] == 75)
        print(
            f"| {label} (75%) | {r['mean_rail_conf_pct']:.1f}% | {r['track_lock_pct']:.1f}% | "
            f"{r['adhesion_mu']:.2f} | **{r['stopping_distance_100kmh_m']:.0f} m** |"
        )
    print(f"\nDone in {time.perf_counter() - t_start:.1f}s!")


if __name__ == "__main__":
    main()