"""
RailSight — v1.1 Decoupled Dual-Thread Real-Time Perception, Physics & Streaming Engine.
Upgrades in v1.1:
  - Automatic multi-clip video catalog with cached JPEG thumbnails & duration metadata.
  - Smooth timeline seeking (Scrubber) that works seamlessly during both Play and Pause.
  - High-contrast pill labels on Cab-View HUD overlays.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from .perception.onnx_engine import RailSegONNX, SignalDetONNX
from .perception.track_geometry import (
    STANDARD_GAUGE_M,
    TrackGeometry,
    TrackGeometryAnalyzer,
)
from .perception.tracker import TemporalTracker, TrackedObject
from .physics.braking import (
    TRAIN_PROFILES,
    BrakingParams,
    BrakingResult,
    compute_braking_physics,
)
from .physics.safety_fsm import SafetyAssessment, SafetyFSM, VirtualHazard
from .storage.event_store import EventStore
from .weather_lab.generator import AdverseWeatherLab, WeatherConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}

ZONE_COLORS_BGR = {
    "ON_RAIL": (40, 45, 225),
    "FOULING_ZONE": (0, 165, 225),
    "OUTSIDE": (110, 118, 130),
}

SIGNAL_COLORS_BGR = {
    "main_signal_stop": (0, 0, 220),
    "main_signal_caution": (0, 175, 220),
    "main_signal_proceed": (45, 185, 65),
    "adjacent_signal": (120, 125, 135),
    "mandatory_stop_sign": (0, 0, 220),
    "speed_restriction": (0, 125, 225),
    "speed_release": (175, 195, 0),
    "hazard_alert_sign": (0, 100, 225),
    "track_advisory_sign": (210, 165, 0),
    "wayside_info": (200, 145, 60),
}


class RailSightEngine:
    """Thread-safe real-time orchestrator for RailSight backend."""

    def __init__(
        self,
        rail_model_path: Path = PROJECT_ROOT / "models" / "rail_seg.onnx",
        signal_model_path: Path = PROJECT_ROOT / "models" / "signals.onnx",
        sample_dir: Path = PROJECT_ROOT / "sample_data",
        data_dir: Path = PROJECT_ROOT / "data",
        work_width: int = 960,
        threads: int = 4,
    ) -> None:
        self.rail_model_path = Path(rail_model_path)
        self.signal_model_path = Path(signal_model_path)
        self.sample_dir = Path(sample_dir)
        self.data_dir = Path(data_dir)
        self.work_width = work_width
        self.threads = threads

        self._rail_seg: Optional[RailSegONNX] = None
        self._signal_det: Optional[SignalDetONNX] = None

        self._geom_analyzer = TrackGeometryAnalyzer(fov_deg=60.0)
        self._obs_tracker = TemporalTracker(min_hits=3, max_missed=5, same_role_only=True)
        self._sig_tracker = TemporalTracker(min_hits=2, max_missed=4, same_role_only=True)
        self._weather_lab = AdverseWeatherLab()
        self._safety_fsm = SafetyFSM(line_speed_limit_kmh=80.0)
        self.event_store = EventStore(
            db_path=self.data_dir / "railsight_events.db",
            snapshots_dir=self.data_dir / "snapshots",
            cooldown_s=4.5,
        )

        # Locks (strictly non-nested)
        self._cfg_lock = threading.Lock()
        self._ai_input_lock = threading.Lock()
        self._perception_lock = threading.Lock()
        self._output_lock = threading.Lock()
        self._catalog_lock = threading.Lock()

        # Video metadata & thumbnail cache keyed by filename -> (mtime, meta_dict, thumb_jpg)
        self._video_cache: dict[str, tuple[float, dict[str, Any], bytes]] = {}

        # Runtime controllable state
        self._braking_params = BrakingParams.from_profile("URBAN_TRAM")
        self._weather_cfg = WeatherConfig()
        self._virtual_hazard = VirtualHazard(active=False)
        self._paused: bool = False
        self._show_outside: bool = False
        self._auto_brake_sim: bool = True
        self._split_weather_preview: bool = False
        self._target_fps: float = 22.0
        self._video_path: Optional[Path] = None
        self._pending_video_path: Optional[Path] = None
        self._pending_seek_pct: Optional[float] = None

        # Shared handoff: Video Thread -> AI Thread
        self._latest_work_degraded: Optional[np.ndarray] = None
        self._latest_frame_idx: int = 0
        self._ai_input_seq: int = 0

        # Shared handoff: AI Thread -> Video/Telemetry Thread
        self._geometry: Optional[TrackGeometry] = None
        self._tracked_obs: list[TrackedObject] = []
        self._tracked_sigs: list[TrackedObject] = []
        self._seg_ms: float = 0.0
        self._sig_ms: float = 0.0
        self._rail_conf: float = 0.0
        self._beside_conf: float = 0.0
        self._baseline_rail_conf: float = 0.88
        self._track_lock_ema: float = 1.0
        self._ai_hz: float = 0.0
        self._sig_every_n_ai: int = 2

        # Shared outputs
        self._latest_jpeg: bytes = self._make_placeholder_jpeg("Initializing RailSight Engine...")
        self._latest_telemetry: dict[str, Any] = {}
        self._video_fps: float = 0.0

        self._stop_event = threading.Event()
        self._video_thread: Optional[threading.Thread] = None
        self._ai_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._video_thread is not None and self._video_thread.is_alive():
            return

        if self.rail_model_path.exists():
            self._rail_seg = RailSegONNX(
                self.rail_model_path,
                track_conf=0.40,
                obstacle_conf=0.52,
                threads=self.threads,
            )
        if self.signal_model_path.exists():
            self._signal_det = SignalDetONNX(
                self.signal_model_path,
                conf_thresh=0.50,
                threads=self.threads,
                horizon_roi=(0.10, 0.05, 0.90, 0.78),
            )

        videos = self.list_videos()
        if videos:
            self._video_path = self.sample_dir / videos[0]

        self._stop_event.clear()
        self._ai_thread = threading.Thread(target=self._ai_loop, name="RailSight-AI", daemon=True)
        self._video_thread = threading.Thread(target=self._video_loop, name="RailSight-Video", daemon=True)
        self._ai_thread.start()
        self._video_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._video_thread is not None:
            self._video_thread.join(timeout=2.5)
        if self._ai_thread is not None:
            self._ai_thread.join(timeout=2.5)

    # ------------------------------------------------------------------
    # Multi-Clip Catalog & Thumbnail Generator
    # ------------------------------------------------------------------
    def list_videos(self) -> list[str]:
        if not self.sample_dir.exists():
            return []
        return sorted(
            p.name for p in self.sample_dir.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )

    def _inspect_video(self, path: Path) -> tuple[dict[str, Any], bytes]:
        mtime = path.stat().st_mtime
        with self._catalog_lock:
            cached = self._video_cache.get(path.name)
            if cached is not None and cached[0] == mtime:
                return cached[1], cached[2]

        cap = cv2.VideoCapture(str(path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_s = round(total_frames / max(1.0, fps), 1) if total_frames > 0 else 0.0

        # Extract a clean representative thumbnail from ~15% into the clip
        target = int(total_frames * 0.15) if total_frames > 15 else 0
        if target > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        cap.release()

        if ok and frame is not None:
            thumb = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            ok_jpg, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 78])
            thumb_bytes = buf.tobytes() if ok_jpg else self._make_placeholder_jpeg(path.name)
        else:
            thumb_bytes = self._make_placeholder_jpeg(path.name)

        label = path.stem.replace("_", " ").replace("-", " ").strip().title()
        meta = {
            "filename": path.name,
            "label": label,
            "duration_s": duration_s,
            "fps": round(fps, 1),
            "width": width,
            "height": height,
            "total_frames": total_frames,
            "thumb_url": f"/api/videos/{path.name}/thumb",
        }
        with self._catalog_lock:
            self._video_cache[path.name] = (mtime, meta, thumb_bytes)
        return meta, thumb_bytes

    def list_video_catalog(self) -> list[dict[str, Any]]:
        catalog: list[dict[str, Any]] = []
        for name in self.list_videos():
            meta, _ = self._inspect_video(self.sample_dir / name)
            catalog.append(meta)
        return catalog

    def get_video_thumbnail(self, filename: str) -> Optional[bytes]:
        candidate = (self.sample_dir / filename).resolve()
        if not candidate.exists() or candidate.parent != self.sample_dir.resolve():
            return None
        _, thumb_bytes = self._inspect_video(candidate)
        return thumb_bytes

    # ------------------------------------------------------------------
    # Control API methods
    # ------------------------------------------------------------------
    def select_video(self, filename: str) -> bool:
        candidate = (self.sample_dir / filename).resolve()
        if not candidate.exists() or candidate.parent != self.sample_dir.resolve():
            return False
        with self._cfg_lock:
            self._pending_video_path = candidate
            self._pending_seek_pct = None
            self._paused = False
        return True

    def set_playback(
        self,
        paused: Optional[bool] = None,
        show_outside: Optional[bool] = None,
        fov_deg: Optional[float] = None,
        seek_pct: Optional[float] = None,
    ) -> None:
        with self._cfg_lock:
            if paused is not None:
                self._paused = paused
            if show_outside is not None:
                self._show_outside = show_outside
            if fov_deg is not None:
                self._geom_analyzer.fov_deg = float(np.clip(fov_deg, 35.0, 100.0))
            if seek_pct is not None:
                self._pending_seek_pct = float(np.clip(seek_pct, 0.0, 99.5))

    def update_train_params(self, payload: dict[str, Any]) -> None:
        with self._cfg_lock:
            if "profile_code" in payload and payload["profile_code"] in TRAIN_PROFILES:
                prof = TRAIN_PROFILES[payload["profile_code"]]
                self._braking_params = BrakingParams.from_profile(prof.code)
                self._safety_fsm.reset(line_speed_limit_kmh=prof.max_speed_kmh)
            if "speed_kmh" in payload and payload["speed_kmh"] is not None:
                self._braking_params.speed_kmh = float(np.clip(payload["speed_kmh"], 0.0, 200.0))
            if "gradient_permille" in payload and payload["gradient_permille"] is not None:
                self._braking_params.gradient_permille = float(np.clip(payload["gradient_permille"], -30.0, 30.0))
            if "braked_weight_pct" in payload and payload["braked_weight_pct"] is not None:
                self._braking_params.braked_weight_pct = float(np.clip(payload["braked_weight_pct"], 50.0, 160.0))
            if "auto_brake_sim" in payload and payload["auto_brake_sim"] is not None:
                self._auto_brake_sim = bool(payload["auto_brake_sim"])

    def update_weather(self, payload: dict[str, Any]) -> None:
        with self._cfg_lock:
            for key in ("fog", "rain", "snow", "dust", "vibration", "low_light"):
                if key in payload and payload[key] is not None:
                    setattr(self._weather_cfg, key, float(np.clip(payload[key], 0.0, 1.0)))
            if "couple_adhesion" in payload and payload["couple_adhesion"] is not None:
                self._weather_cfg.couple_adhesion = bool(payload["couple_adhesion"])
            if "split_preview" in payload and payload["split_preview"] is not None:
                self._split_weather_preview = bool(payload["split_preview"])

    def set_virtual_hazard(
        self,
        active: bool,
        distance_m: float = 110.0,
        zone: str = "ON_RAIL",
        label: str = "virtual_obstacle",
    ) -> None:
        with self._cfg_lock:
            self._virtual_hazard.active = active
            self._virtual_hazard.distance_m = float(np.clip(distance_m, 10.0, 200.0))
            self._virtual_hazard.zone = "FOULING_ZONE" if zone == "FOULING_ZONE" else "ON_RAIL"
            self._virtual_hazard.lateral_m = 1.65 if self._virtual_hazard.zone == "FOULING_ZONE" else 0.0
            self._virtual_hazard.label = label

    def get_latest_jpeg(self) -> bytes:
        with self._output_lock:
            return self._latest_jpeg

    def get_latest_telemetry(self) -> dict[str, Any]:
        with self._output_lock:
            return dict(self._latest_telemetry)

    # ------------------------------------------------------------------
    # Background AI Worker Thread
    # ------------------------------------------------------------------
    def _ai_loop(self) -> None:
        last_seq = -1
        ai_cycle = 0
        ai_hz_ema = 0.0

        while not self._stop_event.is_set():
            with self._ai_input_lock:
                seq = self._ai_input_seq
                frame_bgr = self._latest_work_degraded.copy() if self._latest_work_degraded is not None else None

            if frame_bgr is None or seq == last_seq or self._rail_seg is None:
                time.sleep(0.015)
                continue

            last_seq = seq
            t0 = time.perf_counter()

            seg_out = self._rail_seg.infer(frame_bgr)
            geom = self._geom_analyzer.analyze(seg_out.rail_mask, seg_out.beside_rail_mask)
            dt_ai = max(0.05, 1.0 / max(1.0, ai_hz_ema or 6.0))
            tracked_obs = self._obs_tracker.update(seg_out.obstacles, geometry=geom, dt_sec=dt_ai)

            sig_ms = self._sig_ms
            tracked_sigs = self._tracked_sigs
            if self._signal_det is not None and (ai_cycle % self._sig_every_n_ai == 0):
                sig_out = self._signal_det.infer(frame_bgr, output_scale=1.0)
                sig_ms = sig_out.latency_ms
                tracked_sigs = self._sig_tracker.update(
                    sig_out.detections, geometry=None, dt_sec=dt_ai * self._sig_every_n_ai
                )

            ai_cycle += 1
            elapsed = max(1e-4, time.perf_counter() - t0)
            inst_hz = 1.0 / elapsed
            ai_hz_ema = inst_hz if ai_hz_ema == 0.0 else (0.8 * ai_hz_ema + 0.2 * inst_hz)

            with self._cfg_lock:
                is_clear = self._weather_cfg.is_clear()

            with self._perception_lock:
                self._geometry = geom
                self._tracked_obs = tracked_obs
                self._tracked_sigs = tracked_sigs
                self._seg_ms = seg_out.latency_ms
                self._sig_ms = sig_ms
                self._rail_conf = seg_out.rail_conf
                self._beside_conf = seg_out.beside_rail_conf
                self._track_lock_ema = 0.90 * self._track_lock_ema + 0.10 * (1.0 if geom.valid else 0.0)
                if is_clear and seg_out.rail_conf > 0.55:
                    self._baseline_rail_conf = 0.95 * self._baseline_rail_conf + 0.05 * seg_out.rail_conf
                self._ai_hz = ai_hz_ema

    # ------------------------------------------------------------------
    # Smooth Video, Weather, Physics & HUD Rendering Thread
    # ------------------------------------------------------------------
    def _video_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        current_path: Optional[Path] = None
        last_raw_work: Optional[np.ndarray] = None
        frame_idx = 0
        total_frames = 0
        src_fps = 24.0
        fps_ema = 0.0
        last_tick = time.perf_counter()

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            dt_frame = max(0.01, min(0.25, loop_start - last_tick))
            last_tick = loop_start

            with self._cfg_lock:
                if self._pending_video_path is not None:
                    self._video_path = self._pending_video_path
                    self._pending_video_path = None
                desired_path = self._video_path
                paused = self._paused
                seek_pct = self._pending_seek_pct
                self._pending_seek_pct = None

            if desired_path != current_path:
                if cap is not None:
                    cap.release()
                    cap = None
                current_path = desired_path
                frame_idx = 0
                total_frames = 0
                last_raw_work = None
                self._geom_analyzer.reset()
                self._obs_tracker.reset()
                self._sig_tracker.reset()
                self._safety_fsm.reset()
                if current_path is not None and current_path.exists():
                    cap = cv2.VideoCapture(str(current_path))
                    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    self._target_fps = float(np.clip(src_fps, 15.0, 30.0))

            if cap is None or not cap.isOpened():
                with self._output_lock:
                    self._latest_jpeg = self._make_placeholder_jpeg(
                        "No Cab-View video found in sample_data/ — add .mp4 files"
                    )
                time.sleep(0.2)
                continue

            did_seek = False
            if seek_pct is not None and total_frames > 1:
                target_idx = int(round((seek_pct / 100.0) * (total_frames - 1)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                frame_idx = target_idx
                self._geom_analyzer.reset()
                self._obs_tracker.reset()
                self._sig_tracker.reset()
                did_seek = True

            if not paused or last_raw_work is None or did_seek:
                ok, src_bgr = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    self._obs_tracker.reset()
                    self._sig_tracker.reset()
                    ok, src_bgr = cap.read()
                    if not ok:
                        time.sleep(0.1)
                        continue
                last_raw_work = self._resize_work(src_bgr)
                frame_idx += 1

            with self._cfg_lock:
                weather_cfg = WeatherConfig(**asdict(self._weather_cfg))
                braking_params = BrakingParams(**asdict(self._braking_params))
                vhaz = VirtualHazard(**asdict(self._virtual_hazard))
                show_outside = self._show_outside
                auto_brake = self._auto_brake_sim
                split_preview = self._split_weather_preview
                fov_deg = self._geom_analyzer.fov_deg

            work_degraded = self._weather_lab.apply(last_raw_work, weather_cfg, frame_index=frame_idx)

            with self._ai_input_lock:
                self._latest_work_degraded = work_degraded
                self._latest_frame_idx = frame_idx
                self._ai_input_seq += 1

            with self._perception_lock:
                geom = self._geometry
                tracked_obs = list(self._tracked_obs)
                tracked_sigs = list(self._tracked_sigs)
                seg_ms = self._seg_ms
                sig_ms = self._sig_ms
                rail_conf = self._rail_conf
                beside_conf = self._beside_conf
                baseline_conf = self._baseline_rail_conf
                track_lock_pct = round(self._track_lock_ema * 100.0, 1)
                ai_hz = self._ai_hz

            braking_params.adhesion_mu = weather_cfg.compute_adhesion_mu(dry_mu=0.28)
            braking = compute_braking_physics(braking_params)

            if vhaz.active and not paused:
                vhaz.step(braking.speed_mps, dt_frame)
                with self._cfg_lock:
                    if self._virtual_hazard.active:
                        self._virtual_hazard.distance_m = vhaz.distance_m

            assessment = self._safety_fsm.evaluate(
                braking=braking,
                obstacles=tracked_obs,
                signals=tracked_sigs,
                virtual_hazard=vhaz if vhaz.active else None,
            )

            if auto_brake and not paused and assessment.level == "EMERGENCY_BRAKE" and braking.speed_kmh > 0.0:
                new_v_mps = max(0.0, braking.speed_mps - braking.effective_decel_mps2 * dt_frame)
                with self._cfg_lock:
                    self._braking_params.speed_kmh = round(new_v_mps * 3.6, 1)

            display_base = work_degraded
            if split_preview and not weather_cfg.is_clear():
                display_base = work_degraded.copy()
                split_x = int(display_base.shape[1] * 0.45)
                display_base[:, :split_x] = last_raw_work[:, :split_x]
                cv2.line(display_base, (split_x, 0), (split_x, display_base.shape[0]), (255, 220, 40), 2)
                self._put_label_pill(display_base, "CLEAN REF", (14, display_base.shape[0] - 14), (25, 35, 50), 0.50)
                self._put_label_pill(display_base, "WEATHER STRESS", (split_x + 12, display_base.shape[0] - 14), (20, 90, 130), 0.50)

            hud_frame = self._render_hud(
                display_base,
                geom,
                tracked_obs,
                tracked_sigs,
                assessment,
                braking,
                vhaz if vhaz.active else None,
                show_outside=show_outside,
            )

            self.event_store.maybe_record(
                frame_index=frame_idx,
                assessment=assessment,
                braking=braking,
                weather_severity_pct=weather_cfg.severity_pct,
                annotated_frame_bgr=hud_frame,
            )

            ok_jpg, buf = cv2.imencode(".jpg", hud_frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
            jpg_bytes = buf.tobytes() if ok_jpg else self._latest_jpeg

            conf_drop_pct = 0.0
            if baseline_conf > 0.1:
                conf_drop_pct = round(max(0.0, (baseline_conf - rail_conf) / baseline_conf * 100.0), 1)

            duration_s = round(total_frames / max(1.0, src_fps), 1) if total_frames > 0 else 0.0
            current_time_s = round(frame_idx / max(1.0, src_fps), 1)
            progress_pct = round(min(100.0, (frame_idx / max(1, total_frames)) * 100.0), 1) if total_frames > 0 else 0.0

            loop_dt = max(1e-4, time.perf_counter() - loop_start)
            target_dt = 1.0 / self._target_fps
            if loop_dt < target_dt:
                time.sleep(target_dt - loop_dt)

            total_dt = max(1e-4, time.perf_counter() - loop_start)
            inst_fps = 1.0 / total_dt
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            telemetry = {
                "frame_index": frame_idx,
                "total_frames": total_frames,
                "current_time_s": current_time_s,
                "duration_s": duration_s,
                "video_progress_pct": progress_pct,
                "video_name": current_path.name if current_path else None,
                "paused": paused,
                "fov_deg": round(fov_deg, 1),
                "show_outside": show_outside,
                "auto_brake_sim": auto_brake,
                "braking": asdict(braking),
                "train_profile": braking_params.profile_code,
                "braked_weight_pct": braking_params.braked_weight_pct,
                "safety": asdict(assessment),
                "track": {
                    "valid": bool(geom.valid) if geom else False,
                    "max_visible_distance_m": round(geom.max_visible_distance_m, 1) if (geom and geom.valid) else 0.0,
                    "rail_conf": round(rail_conf, 3),
                    "beside_rail_conf": round(beside_conf, 3),
                    "baseline_rail_conf": round(baseline_conf, 3),
                    "confidence_drop_pct": conf_drop_pct,
                    "track_lock_pct": track_lock_pct,
                    "bev_centerline_m": [
                        [round(lat, 2), round(dist, 1)]
                        for lat, dist in (geom.bev_centerline_m[::2] if (geom and geom.valid) else [])
                    ],
                },
                "obstacles": [
                    {
                        "track_id": o.track_id,
                        "name": o.name,
                        "zone": o.zone,
                        "confidence": round(o.confidence, 2),
                        "distance_m": round(o.distance_m, 1) if o.distance_m is not None else None,
                        "lateral_m": round(o.lateral_m, 2) if o.lateral_m is not None else None,
                        "uncertainty_m": round(o.uncertainty_m, 1) if o.uncertainty_m is not None else None,
                    }
                    for o in tracked_obs
                    if o.confirmed
                ],
                "signals": [
                    {
                        "track_id": s.track_id,
                        "name": s.name,
                        "role": s.role,
                        "confidence": round(s.confidence, 2),
                    }
                    for s in tracked_sigs
                    if s.confirmed
                ],
                "virtual_hazard": {
                    "active": vhaz.active,
                    "label": vhaz.label,
                    "zone": vhaz.zone,
                    "distance_m": round(vhaz.distance_m, 1),
                    "lateral_m": round(vhaz.lateral_m, 2),
                },
                "weather": {
                    **asdict(weather_cfg),
                    "severity_pct": weather_cfg.severity_pct,
                    "split_preview": split_preview,
                },
                "perf": {
                    "video_fps": round(fps_ema, 1),
                    "ai_hz": round(ai_hz, 1),
                    "seg_ms": round(seg_ms, 1),
                    "sig_ms": round(sig_ms, 1),
                },
            }

            with self._output_lock:
                self._latest_jpeg = jpg_bytes
                self._latest_telemetry = telemetry
                self._video_fps = fps_ema

        if cap is not None:
            cap.release()

    # ------------------------------------------------------------------
    # Rendering Helpers
    # ------------------------------------------------------------------
    def _resize_work(self, src_bgr: np.ndarray) -> np.ndarray:
        h, w = src_bgr.shape[:2]
        if self.work_width > 0 and w > self.work_width:
            scale = self.work_width / float(w)
            return cv2.resize(src_bgr, (self.work_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        return src_bgr

    @staticmethod
    def _put_label_pill(
        img: np.ndarray,
        text: str,
        org: tuple[int, int],
        bg_color: tuple[int, int, int],
        scale: float = 0.48,
    ) -> None:
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x, y = org
        x = max(4, min(img.shape[1] - tw - 8, x))
        y = max(th + 6, y)
        cv2.rectangle(img, (x - 4, y - th - 5), (x + tw + 4, y + baseline + 2), bg_color, -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (250, 252, 255), 1, cv2.LINE_AA)

    def _render_hud(
        self,
        frame_bgr: np.ndarray,
        geom: Optional[TrackGeometry],
        obstacles: list[TrackedObject],
        signals: list[TrackedObject],
        assessment: SafetyAssessment,
        braking: BrakingResult,
        vhaz: Optional[VirtualHazard],
        show_outside: bool = False,
    ) -> np.ndarray:
        vis = frame_bgr.copy()

        if assessment.level == "EMERGENCY_BRAKE":
            rail_fill = (35, 35, 235)
            rail_edge = (60, 80, 255)
        elif assessment.level == "WARNING":
            rail_fill = (0, 175, 255)
            rail_edge = (40, 220, 255)
        else:
            rail_fill = (55, 190, 95)
            rail_edge = (85, 255, 165)

        if geom is not None:
            overlay = vis.copy()
            if np.any(geom.clean_beside_mask):
                overlay[geom.clean_beside_mask > 0] = (0, 170, 210)
            if np.any(geom.clean_rail_mask):
                overlay[geom.clean_rail_mask > 0] = rail_fill
            vis = cv2.addWeighted(overlay, 0.24, vis, 0.76, 0)

            if geom.valid and len(geom.left_curve_pts) >= 2:
                cv2.polylines(vis, [geom.left_curve_pts], False, rail_edge, 2, cv2.LINE_AA)
                cv2.polylines(vis, [geom.right_curve_pts], False, rail_edge, 2, cv2.LINE_AA)
                cv2.polylines(vis, [geom.center_curve_pts], False, (220, 255, 235), 1, cv2.LINE_AA)

            if vhaz is not None and vhaz.active and geom.valid and geom.w_slope > 0.01:
                target_w_px = (geom.focal_px * STANDARD_GAUGE_M) / max(3.0, vhaz.distance_m)
                target_y = (target_w_px - geom.w_intercept) / geom.w_slope
                y_clamped = float(np.clip(target_y, geom.y_min, geom.y_max))
                xc = float(np.interp(y_clamped, geom.sample_ys, geom.center_xs))
                cx = int(round(xc + (vhaz.lateral_m / STANDARD_GAUGE_M) * max(10.0, target_w_px)))
                cy = int(round(y_clamped))
                half = int(np.clip(target_w_px * 0.42, 16, 85))
                col = (35, 35, 220) if vhaz.zone == "ON_RAIL" else (0, 165, 220)
                pts = np.array(
                    [[cx, cy - half], [cx + half, cy - half // 2], [cx, cy], [cx - half, cy - half // 2]],
                    dtype=np.int32,
                )
                cv2.polylines(vis, [pts], True, col, 2, cv2.LINE_AA)
                cv2.rectangle(vis, (cx - half, cy - int(half * 1.15)), (cx + half, cy), col, 2)
                self._put_label_pill(
                    vis,
                    f"SIM HAZARD [{vhaz.zone}] {vhaz.distance_m:.1f}m",
                    (max(8, cx - half), max(22, cy - int(half * 1.15) - 8)),
                    bg_color=col,
                    scale=0.48,
                )

        for obs in obstacles:
            if not obs.confirmed:
                continue
            if obs.zone == "OUTSIDE" and not show_outside:
                continue
            x1, y1, x2, y2 = map(int, obs.bbox_xyxy)
            col = ZONE_COLORS_BGR[obs.zone]
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 3 if obs.zone == "ON_RAIL" else 2)
            d_txt = f"{obs.distance_m:.1f}m" if obs.distance_m is not None else "--"
            self._put_label_pill(
                vis,
                f"#{obs.track_id} {obs.name} [{obs.zone}] {d_txt}",
                (x1, max(20, y1 - 7)),
                bg_color=col,
                scale=0.46,
            )

        for sig in signals:
            if not sig.confirmed:
                continue
            x1, y1, x2, y2 = map(int, sig.bbox_xyxy)
            col = SIGNAL_COLORS_BGR.get(sig.role, (255, 200, 100))
            is_nline = sig.role == "adjacent_signal"
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 1 if is_nline else 2)
            prefix = "[NLine-IGN] " if is_nline else ""
            self._put_label_pill(
                vis,
                f"{prefix}{sig.name} {sig.confidence:.2f}",
                (x1, max(18, y1 - 6)),
                bg_color=(55, 65, 80) if is_nline else col,
                scale=0.44,
            )

        badge_col = (40, 45, 210) if assessment.level == "EMERGENCY_BRAKE" else (
            (0, 145, 210) if assessment.level == "WARNING" else (25, 32, 42)
        )
        h, w = vis.shape[:2]
        cv2.rectangle(vis, (w - 280, 10), (w - 10, 58), badge_col, -1)
        cv2.putText(
            vis,
            f"{assessment.level} | V={braking.speed_kmh:.0f}km/h",
            (w - 270, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (245, 248, 252),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"S_stop={braking.stopping_distance_m:.0f}m | mu={braking.adhesion_mu:.2f}",
            (w - 270, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (220, 232, 240),
            1,
            cv2.LINE_AA,
        )
        return vis

    @staticmethod
    def _make_placeholder_jpeg(message: str) -> bytes:
        img = np.full((540, 960, 3), (18, 22, 30), dtype=np.uint8)
        cv2.putText(img, "RailSight ADAS", (360, 245), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 220, 180), 2, cv2.LINE_AA)
        cv2.putText(img, message, (180, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (200, 210, 220), 1, cv2.LINE_AA)
        _, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()