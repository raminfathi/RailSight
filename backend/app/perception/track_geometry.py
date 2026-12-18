"""
RailSight — Upgraded Track Geometry Analyzer (Curved-Track Spline + Stable Perspective Depth).
Key geometric decoupling:
  1. Centerline x_c(y) is extracted via Median + Savitzky-Golay (order 3) over 32 vertical
     stations with EMA temporal smoothing -> hugs sharp curves, switches, and S-curves!
  2. Perspective gauge width W_px(y) is fit with a weighted linear vanishing-line model
     (higher weight on wide bottom rows) -> eliminates near-horizon distance jitter!
  3. Computes curved BEV centerline points (lateral_curve_m, distance_m) for curved radar tracks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter


STANDARD_GAUGE_M = 1.435
ON_RAIL_HALF_WIDTH_M = 1.15
FOULING_HALF_WIDTH_M = 2.35

ZoneType = Literal["ON_RAIL", "FOULING_ZONE", "OUTSIDE"]


def _safe_savgol(arr: np.ndarray, window: int = 11, polyorder: int = 3) -> np.ndarray:
    n = len(arr)
    if n <= polyorder + 2:
        return arr.copy()
    win = min(window, n if n % 2 == 1 else n - 1)
    if win <= polyorder:
        return arr.copy()
    return savgol_filter(arr, window_length=win, polyorder=polyorder)


@dataclass
class TrackGeometry:
    """Stabilized curved geometric representation of the ego railway track."""
    valid: bool
    frame_w: int
    frame_h: int
    fov_deg: float
    focal_px: float
    clean_rail_mask: np.ndarray
    clean_beside_mask: np.ndarray
    # Sampled vertical stations (monotonically increasing from y_min to y_max)
    sample_ys: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    center_xs: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    widths_px: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))
    # Linear perspective width model: W(y) = w_slope * y + w_intercept
    w_slope: float = 0.0
    w_intercept: float = 10.0
    y_min: int = 0
    y_max: int = 0
    max_visible_distance_m: float = 0.0
    # Rendered polylines in image coordinates
    left_curve_pts: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int32))
    right_curve_pts: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int32))
    center_curve_pts: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int32))
    # Curved track centerline in BEV metric space: list of (lateral_curve_m, distance_m)
    bev_centerline_m: list[tuple[float, float]] = field(default_factory=list)
    coasting_frames: int = 0

    def eval_rail_at_y(self, y: float) -> Optional[tuple[float, float, float, float]]:
        """Return (x_left, x_right, x_center, stable_width_px) at image row y."""
        if not self.valid or len(self.sample_ys) < 2:
            return None
        y_clamped = float(np.clip(y, self.y_min, self.y_max))
        xc = float(np.interp(y_clamped, self.sample_ys, self.center_xs))
        # Use linear perspective width for rock-steady metric distance
        w_lin = self.w_slope * y_clamped + self.w_intercept
        w_raw = float(np.interp(y_clamped, self.sample_ys, self.widths_px))
        w_stable = max(4.0, 0.75 * w_lin + 0.25 * w_raw)
        return xc - 0.5 * w_stable, xc + 0.5 * w_stable, xc, w_stable

    def estimate_point_metric(
        self, x: float, y: float
    ) -> tuple[Optional[float], Optional[float], Optional[float]]:
        rail_slice = self.eval_rail_at_y(y)
        if rail_slice is None:
            return None, None, None

        _, _, xc, w_px = rail_slice
        distance_m = float(np.clip((self.focal_px * STANDARD_GAUGE_M) / w_px, 2.0, 250.0))
        lateral_m = float(np.clip(((x - xc) / w_px) * STANDARD_GAUGE_M, -25.0, 25.0))
        uncertainty_m = float(np.clip(distance_m * (1.8 / w_px), 0.4, 35.0))
        return distance_m, lateral_m, uncertainty_m

    def classify_obstacle_zone(
        self, bbox_xyxy: tuple[float, float, float, float]
    ) -> tuple[ZoneType, Optional[float], Optional[float], Optional[float]]:
        x1, y1, x2, y2 = bbox_xyxy
        bc_x = 0.5 * (x1 + x2)
        bc_y = y2
        dist_m, lat_m, unc_m = self.estimate_point_metric(bc_x, bc_y)

        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)
        fx1 = int(np.clip(x1 + 0.15 * box_w, 0, self.frame_w - 1))
        fx2 = int(np.clip(x2 - 0.15 * box_w, fx1 + 1, self.frame_w))
        fy1 = int(np.clip(y2 - max(4.0, 0.15 * box_h), 0, self.frame_h - 1))
        fy2 = int(np.clip(y2, fy1 + 1, self.frame_h))

        foot_area = float(max(1, (fx2 - fx1) * (fy2 - fy1)))
        rail_overlap = float(np.count_nonzero(self.clean_rail_mask[fy1:fy2, fx1:fx2])) / foot_area
        beside_overlap = float(np.count_nonzero(self.clean_beside_mask[fy1:fy2, fx1:fx2])) / foot_area
        near_track = self.valid and (bc_y >= self.y_min - 15)

        if rail_overlap >= 0.12 or (
            near_track and lat_m is not None and abs(lat_m) <= ON_RAIL_HALF_WIDTH_M
        ):
            return "ON_RAIL", dist_m, lat_m, unc_m

        if beside_overlap >= 0.15 or (
            near_track and lat_m is not None and abs(lat_m) <= FOULING_HALF_WIDTH_M
        ):
            return "FOULING_ZONE", dist_m, lat_m, unc_m

        return "OUTSIDE", dist_m, lat_m, unc_m


class TrackGeometryAnalyzer:
    """Stateful curved-track stabilizer using station-wise Savitzky-Golay + EMA."""

    NUM_STATIONS = 32

    def __init__(
        self,
        fov_deg: float = 60.0,
        ema_alpha: float = 0.35,
        max_coast_frames: int = 6,
    ) -> None:
        self.fov_deg = fov_deg
        self.ema_alpha = ema_alpha
        self.max_coast_frames = max_coast_frames

        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))

        self._sample_ys: Optional[np.ndarray] = None
        self._center_xs: Optional[np.ndarray] = None
        self._widths_px: Optional[np.ndarray] = None
        self._w_slope: float = 0.0
        self._w_intercept: float = 10.0
        self._coasting: int = 0

    def reset(self) -> None:
        self._sample_ys = None
        self._center_xs = None
        self._widths_px = None
        self._coasting = 0

    def _isolate_ego_rail(self, raw_rail_mask: np.ndarray) -> np.ndarray:
        h, w = raw_rail_mask.shape[:2]
        if not np.any(raw_rail_mask):
            return np.zeros((h, w), dtype=np.uint8)

        closed = cv2.morphologyEx(raw_rail_mask, cv2.MORPH_CLOSE, self._morph_kernel)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed)
        if num_labels <= 1:
            return np.zeros((h, w), dtype=np.uint8)

        min_area = int(0.004 * h * w)
        anchor_y0 = int(0.65 * h)
        anchor_x0 = int(0.20 * w)
        anchor_x1 = int(0.80 * w)

        best_label = -1
        best_score = -1.0
        for cid in range(1, num_labels):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            comp_mask = labels == cid
            anchor_hits = int(np.count_nonzero(comp_mask[anchor_y0:h, anchor_x0:anchor_x1]))
            cx = float(centroids[cid][0])
            center_penalty = abs(cx - 0.5 * w) / (0.5 * w)
            score = anchor_hits * 4.0 + area * (1.0 - 0.5 * center_penalty)
            if score > best_score:
                best_score = score
                best_label = cid

        if best_label < 0:
            return np.zeros((h, w), dtype=np.uint8)

        out = np.zeros((h, w), dtype=np.uint8)
        out[labels == best_label] = 255
        return out

    def _clean_beside_rail(
        self, raw_beside_mask: np.ndarray, clean_rail_mask: np.ndarray
    ) -> np.ndarray:
        h, w = raw_beside_mask.shape[:2]
        if not np.any(raw_beside_mask) or not np.any(clean_rail_mask):
            return np.zeros((h, w), dtype=np.uint8)

        closed = cv2.morphologyEx(raw_beside_mask, cv2.MORPH_CLOSE, self._morph_kernel)
        rail_vicinity = cv2.dilate(clean_rail_mask, self._dilate_kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
        out = np.zeros((h, w), dtype=np.uint8)
        min_area = int(0.002 * h * w)
        for cid in range(1, num_labels):
            if stats[cid, cv2.CC_STAT_AREA] < min_area:
                continue
            comp = labels == cid
            if np.any(comp & (rail_vicinity > 0)):
                out[comp] = 255
        out[clean_rail_mask > 0] = 0
        return out

    def _extract_curved_stations(
        self, clean_rail_mask: np.ndarray
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
        h, w = clean_rail_mask.shape[:2]
        ys: list[float] = []
        xcs: list[float] = []
        ws: list[float] = []

        # Scan top-to-bottom so ys are strictly increasing
        for y in range(2, h - 1, 3):
            xs = np.flatnonzero(clean_rail_mask[y])
            if len(xs) < 5:
                continue
            xl = float(xs[0])
            xr = float(xs[-1])
            width = xr - xl
            if width < 5.0 or width > 0.85 * w:
                continue
            ys.append(float(y))
            xcs.append(0.5 * (xl + xr))
            ws.append(width)

        if len(ys) < 10:
            return None

        ys_arr = np.array(ys, dtype=np.float64)
        xc_arr = np.array(xcs, dtype=np.float64)
        w_arr = np.array(ws, dtype=np.float64)

        # 1. Remove single-row mask spikes with median filter, then smooth curves with Savitzky-Golay
        if len(ys_arr) >= 7:
            xc_arr = median_filter(xc_arr, size=5, mode="nearest")
            w_arr = median_filter(w_arr, size=5, mode="nearest")

        xc_smooth = _safe_savgol(xc_arr, window=15, polyorder=3)
        w_smooth = _safe_savgol(w_arr, window=15, polyorder=2)

        # 2. Fit weighted linear perspective width model W(y) = m*y + b
        # Weight by sqrt(width) so wider bottom rows anchor the perspective slope accurately
        weights = np.sqrt(np.maximum(4.0, w_smooth))
        slope, intercept = np.polyfit(ys_arr, w_smooth, deg=1, w=weights)
        slope = max(0.02, float(slope))

        # 3. Resample onto fixed 32 stations from y_min to y_max for clean temporal EMA
        grid_ys = np.linspace(ys_arr[0], ys_arr[-1], self.NUM_STATIONS)
        grid_xc = np.interp(grid_ys, ys_arr, xc_smooth)
        grid_w = np.maximum(4.0, np.interp(grid_ys, ys_arr, w_smooth))
        return grid_ys, grid_xc, grid_w, slope, float(intercept)

    def analyze(
        self, raw_rail_mask: np.ndarray, raw_beside_mask: np.ndarray
    ) -> TrackGeometry:
        h, w = raw_rail_mask.shape[:2]
        focal_px = (0.5 * w) / np.tan(np.deg2rad(0.5 * self.fov_deg))

        clean_rail = self._isolate_ego_rail(raw_rail_mask)
        clean_beside = self._clean_beside_rail(raw_beside_mask, clean_rail)

        extracted = self._extract_curved_stations(clean_rail)
        if extracted is not None:
            g_ys, g_xc, g_w, slope_new, int_new = extracted
            if self._sample_ys is None or self._coasting > 0:
                self._sample_ys = g_ys
                self._center_xs = g_xc
                self._widths_px = g_w
                self._w_slope = slope_new
                self._w_intercept = int_new
            else:
                a = self.ema_alpha
                self._sample_ys = a * g_ys + (1.0 - a) * self._sample_ys
                self._center_xs = a * g_xc + (1.0 - a) * self._center_xs
                self._widths_px = a * g_w + (1.0 - a) * self._widths_px
                self._w_slope = a * slope_new + (1.0 - a) * self._w_slope
                self._w_intercept = a * int_new + (1.0 - a) * self._w_intercept
            self._coasting = 0
        else:
            if self._sample_ys is not None and self._coasting < self.max_coast_frames:
                self._coasting += 1
            else:
                self._sample_ys = None
                self._center_xs = None
                self._widths_px = None

        if self._sample_ys is None or self._center_xs is None or self._widths_px is None:
            return TrackGeometry(
                valid=False,
                frame_w=w,
                frame_h=h,
                fov_deg=self.fov_deg,
                focal_px=focal_px,
                clean_rail_mask=clean_rail,
                clean_beside_mask=clean_beside,
            )

        ys = self._sample_ys
        xcs = self._center_xs
        w_lin = np.maximum(4.0, self._w_slope * ys + self._w_intercept)
        # Blend 65% linear width + 35% smoothed raw width for tight visual curve hugging
        w_vis = np.maximum(4.0, 0.65 * w_lin + 0.35 * self._widths_px)

        xls = np.clip(xcs - 0.5 * w_vis, 0, w - 1)
        xrs = np.clip(xcs + 0.5 * w_vis, 0, w - 1)

        left_curve = np.stack([xls, ys], axis=1).astype(np.int32)
        right_curve = np.stack([xrs, ys], axis=1).astype(np.int32)
        center_curve = np.stack([np.clip(xcs, 0, w - 1), ys], axis=1).astype(np.int32)

        # Estimate curved BEV centerline relative to lower-track heading tangent
        bottom_slice = max(6, len(ys) // 3)
        tan_slope, tan_int = np.polyfit(ys[-bottom_slice:], xcs[-bottom_slice:], deg=1)
        tan_xs = tan_slope * ys + tan_int

        bev_centerline_m: list[tuple[float, float]] = []
        for y_val, xc_val, tx_val, w_val in zip(ys, xcs, tan_xs, w_lin):
            dist_m = float(np.clip((focal_px * STANDARD_GAUGE_M) / max(4.0, w_val), 2.0, 220.0))
            lat_curve_m = float(np.clip(((xc_val - tx_val) / max(4.0, w_val)) * STANDARD_GAUGE_M, -12.0, 12.0))
            bev_centerline_m.append((lat_curve_m, dist_m))

        max_vis_m = float(np.clip((focal_px * STANDARD_GAUGE_M) / max(4.0, float(w_lin[0])), 10.0, 250.0))

        return TrackGeometry(
            valid=True,
            frame_w=w,
            frame_h=h,
            fov_deg=self.fov_deg,
            focal_px=focal_px,
            clean_rail_mask=clean_rail,
            clean_beside_mask=clean_beside,
            sample_ys=ys.copy(),
            center_xs=xcs.copy(),
            widths_px=self._widths_px.copy(),
            w_slope=self._w_slope,
            w_intercept=self._w_intercept,
            y_min=int(round(float(ys[0]))),
            y_max=int(round(float(ys[-1]))),
            max_visible_distance_m=max_vis_m,
            left_curve_pts=left_curve,
            right_curve_pts=right_curve,
            center_curve_pts=center_curve,
            bev_centerline_m=bev_centerline_m,
            coasting_frames=self._coasting,
        )