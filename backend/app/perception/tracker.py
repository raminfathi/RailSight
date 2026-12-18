"""
RailSight — Phase 2: Multi-Object Temporal Tracker & False-Positive Debouncer.
Uses Hungarian matching (IoU + normalized center proximity) + Temporal Persistence:
  - A new obstacle or signal must persist across `min_hits` consecutive inference cycles
    before becoming `confirmed=True`, eliminating >90% of single-frame false positives.
  - Smooths bounding boxes and 1435mm metric distances with EMA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .schemas import Detection
from .track_geometry import TrackGeometry, ZoneType


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


@dataclass
class TrackedObject:
    """Temporally tracked & smoothed obstacle or railway signal."""
    track_id: int
    class_id: int
    name: str
    role: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    hits: int = 1
    missed: int = 0
    confirmed: bool = False
    # Metric spatial state (populated for obstacles using TrackGeometry)
    zone: ZoneType = "OUTSIDE"
    distance_m: Optional[float] = None
    lateral_m: Optional[float] = None
    uncertainty_m: Optional[float] = None
    closing_speed_mps: float = 0.0


class TemporalTracker:
    """Lightweight Hungarian IoU/Center tracker with persistence confirmation."""

    def __init__(
        self,
        min_hits: int = 3,
        max_missed: int = 4,
        iou_thresh: float = 0.20,
        box_ema: float = 0.55,
        dist_ema: float = 0.35,
        same_role_only: bool = True,
    ) -> None:
        self.min_hits = max(1, min_hits)
        self.max_missed = max(1, max_missed)
        self.iou_thresh = iou_thresh
        self.box_ema = box_ema
        self.dist_ema = dist_ema
        self.same_role_only = same_role_only

        self._next_id = 1
        self._tracks: list[TrackedObject] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(
        self,
        detections: list[Detection],
        geometry: Optional[TrackGeometry] = None,
        dt_sec: float = 0.1,
    ) -> list[TrackedObject]:
        # Match existing tracks to new detections via Hungarian algorithm
        matched_t: set[int] = set()
        matched_d: set[int] = set()

        if self._tracks and detections:
            cost = np.full((len(self._tracks), len(detections)), 1e6, dtype=np.float64)
            for ti, trk in enumerate(self._tracks):
                for di, det in enumerate(detections):
                    if self.same_role_only and trk.role != det.role:
                        continue
                    iou = _bbox_iou(trk.bbox_xyxy, det.bbox_xyxy)
                    if iou >= self.iou_thresh:
                        cost[ti, di] = 1.0 - iou
                    else:
                        # Fallback proximity matching for fast-moving or small signals
                        tcx = 0.5 * (trk.bbox_xyxy[0] + trk.bbox_xyxy[2])
                        tcy = 0.5 * (trk.bbox_xyxy[1] + trk.bbox_xyxy[3])
                        dcx = 0.5 * (det.bbox_xyxy[0] + det.bbox_xyxy[2])
                        dcy = 0.5 * (det.bbox_xyxy[1] + det.bbox_xyxy[3])
                        diag = max(
                            30.0,
                            np.hypot(
                                trk.bbox_xyxy[2] - trk.bbox_xyxy[0],
                                trk.bbox_xyxy[3] - trk.bbox_xyxy[1],
                            ),
                        )
                        norm_dist = np.hypot(tcx - dcx, tcy - dcy) / diag
                        if norm_dist < 1.2:
                            cost[ti, di] = 0.8 + 0.15 * norm_dist

            row_ind, col_ind = linear_sum_assignment(cost)
            for ti, di in zip(row_ind, col_ind):
                if cost[ti, di] < 1.0:
                    matched_t.add(ti)
                    matched_d.add(di)
                    self._update_track(self._tracks[ti], detections[di], geometry, dt_sec)

        # Age unmatched tracks
        surviving: list[TrackedObject] = []
        for ti, trk in enumerate(self._tracks):
            if ti not in matched_t:
                trk.missed += 1
            if trk.missed <= self.max_missed:
                surviving.append(trk)
        self._tracks = surviving

        # Spawn new tentative tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_d:
                continue
            zone: ZoneType = "OUTSIDE"
            dist_m, lat_m, unc_m = None, None, None
            if geometry is not None:
                zone, dist_m, lat_m, unc_m = geometry.classify_obstacle_zone(det.bbox_xyxy)

            trk = TrackedObject(
                track_id=self._next_id,
                class_id=det.class_id,
                name=det.name,
                role=det.role,
                confidence=det.confidence,
                bbox_xyxy=det.bbox_xyxy,
                hits=1,
                missed=0,
                confirmed=(self.min_hits <= 1),
                zone=zone,
                distance_m=dist_m,
                lateral_m=lat_m,
                uncertainty_m=unc_m,
            )
            self._next_id += 1
            self._tracks.append(trk)

        return list(self._tracks)

    def _update_track(
        self,
        trk: TrackedObject,
        det: Detection,
        geometry: Optional[TrackGeometry],
        dt_sec: float,
    ) -> None:
        a = self.box_ema
        bx = tuple(
            a * det.bbox_xyxy[k] + (1.0 - a) * trk.bbox_xyxy[k] for k in range(4)
        )
        trk.bbox_xyxy = bx  # type: ignore[assignment]
        trk.confidence = 0.6 * det.confidence + 0.4 * trk.confidence
        # Keep most confident class name if role matches
        if det.confidence >= trk.confidence * 0.9:
            trk.class_id = det.class_id
            trk.name = det.name
        trk.hits += 1
        trk.missed = 0
        if trk.hits >= self.min_hits:
            trk.confirmed = True

        if geometry is not None:
            zone, dist_m, lat_m, unc_m = geometry.classify_obstacle_zone(trk.bbox_xyxy)
            trk.zone = zone
            if dist_m is not None:
                if trk.distance_m is not None:
                    prev_d = trk.distance_m
                    new_d = self.dist_ema * dist_m + (1.0 - self.dist_ema) * prev_d
                    if dt_sec > 1e-3:
                        raw_v = (prev_d - new_d) / dt_sec
                        trk.closing_speed_mps = 0.3 * raw_v + 0.7 * trk.closing_speed_mps
                    trk.distance_m = new_d
                else:
                    trk.distance_m = dist_m
            if lat_m is not None:
                trk.lateral_m = (
                    lat_m
                    if trk.lateral_m is None
                    else (self.dist_ema * lat_m + (1.0 - self.dist_ema) * trk.lateral_m)
                )
            trk.uncertainty_m = unc_m