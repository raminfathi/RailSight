"""
RailSight — Phase 4: Adverse Weather Stress-Test Lab (Inspired by TRR / SAGE 2026 Paper).
DOI: 10.1177/03611981261448537 — "Enhancing Rail Obstacle Detection Systems:
Optimizing Accuracy in Adverse Weather Conditions"

Real-time CPU procedural degradation engine supporting:
  1. Depth-aware Exponential Fog / Mist
  2. Slanted Motion-Blurred Rain
  3. Multi-scale Drifting Snow
  4. Iranian Corridor Dust / Sandstorm (Ochre Atmospheric Scattering)
  5. Train Vibration / Rail-Joint Camera Shake + Directional Blur
  6. Low-Light / Tunnel Transition (Gamma + Locomotive Headlight Beam + ISO Noise)

Also dynamically couples railhead adhesion μ to active precipitation/weather!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass
class WeatherConfig:
    """Normalized [0.0, 1.0] intensities for live Weather Lab sliders."""
    fog: float = 0.0
    rain: float = 0.0
    snow: float = 0.0
    dust: float = 0.0
    vibration: float = 0.0
    low_light: float = 0.0
    couple_adhesion: bool = True

    def is_clear(self) -> bool:
        return (
            self.fog <= 0.01
            and self.rain <= 0.01
            and self.snow <= 0.01
            and self.dust <= 0.01
            and self.vibration <= 0.01
            and self.low_light <= 0.01
        )

    @property
    def severity_pct(self) -> float:
        """Overall composite weather stress index [0..100%]."""
        vals = [self.fog, self.rain, self.snow, self.dust, self.vibration, self.low_light]
        # Blend peak intensity and mean intensity for realistic severity score
        peak = max(vals)
        mean = sum(vals) / len(vals)
        return round(min(100.0, (0.65 * peak + 0.35 * mean) * 100.0), 1)

    def compute_adhesion_mu(self, dry_mu: float = 0.28) -> float:
        """
        Estimate effective wheel-rail adhesion coefficient μ from weather conditions:
          - Dry rail: ~0.28
          - Heavy rain: drops toward ~0.13
          - Heavy snow / ice: drops toward ~0.07
          - Dust / mist: mild reduction
        """
        if not self.couple_adhesion:
            return dry_mu
        mu = dry_mu
        mu -= 0.15 * self.rain
        mu -= 0.21 * self.snow
        mu -= 0.05 * self.fog
        mu -= 0.06 * self.dust
        return round(max(0.06, min(dry_mu, mu)), 3)


class AdverseWeatherLab:
    """Fast vectorized CPU adverse-weather generator for live Cab-View stress testing."""

    def __init__(self) -> None:
        self._cached_shape: tuple[int, int] = (0, 0)
        self._depth_map: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._headlight_mask: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._rng = np.random.default_rng(42)

    def _ensure_maps(self, h: int, w: int) -> None:
        if self._cached_shape == (h, w):
            return
        self._cached_shape = (h, w)
        # Pseudo-depth map: top/horizon = 1.0 (far), bottom/sleepers = 0.08 (near)
        y_norm = np.linspace(1.0, 0.08, h, dtype=np.float32)[:, None]
        self._depth_map = np.repeat(y_norm, w, axis=1)

        # Locomotive twin-headlight illumination cone centered near lower-middle track
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx - 0.50 * w) / (0.34 * w)
        yn = (yy - 0.72 * h) / (0.42 * h)
        cone = np.exp(-0.5 * (xn * xn + yn * yn))
        self._headlight_mask = np.clip(cone, 0.0, 1.0)

    def apply(
        self, frame_bgr: np.ndarray, cfg: WeatherConfig, frame_index: int = 0
    ) -> np.ndarray:
        if cfg.is_clear():
            return frame_bgr

        h, w = frame_bgr.shape[:2]
        self._ensure_maps(h, w)
        out = frame_bgr.copy()

        # 1. Low-light / Tunnel Transition (fast 256-LUT gamma + locomotive headlight cone)
        if cfg.low_light > 0.01:
            gamma = 1.0 + 2.4 * cfg.low_light
            scale = 1.0 - 0.55 * cfg.low_light
            lut = np.array(
                [np.clip(((i / 255.0) ** gamma) * 255.0 * scale, 0, 255) for i in range(256)],
                dtype=np.uint8,
            )
            dark = cv2.LUT(out, lut)
            # Blend back warm headlight illumination near the track
            beam = (self._headlight_mask * (0.65 * cfg.low_light))[..., None]
            out = np.clip(
                dark.astype(np.float32) * (1.0 - beam)
                + out.astype(np.float32) * beam * np.array([0.88, 0.96, 1.05], dtype=np.float32),
                0,
                255,
            ).astype(np.uint8)
            # Subtle night sensor noise
            if cfg.low_light > 0.35:
                noise = self._rng.integers(
                    -int(14 * cfg.low_light),
                    int(14 * cfg.low_light) + 1,
                    size=(h, w, 1),
                    dtype=np.int16,
                )
                out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # 2. Depth-aware Exponential Fog / Mist: I_out = I*T + A*(1 - T)
        if cfg.fog > 0.01:
            beta = 0.4 + 2.9 * cfg.fog
            trans = np.exp(-beta * self._depth_map)[..., None]
            airlight = np.array([218.0, 224.0, 228.0], dtype=np.float32)
            out = np.clip(
                out.astype(np.float32) * trans + airlight * (1.0 - trans), 0, 255
            ).astype(np.uint8)

        # 3. Dust / Sandstorm (Ochre Atmospheric Scattering — Iranian Rail Corridors)
        if cfg.dust > 0.01:
            beta_d = 0.35 + 2.4 * cfg.dust
            trans_d = np.exp(-beta_d * (0.35 + 0.65 * self._depth_map))[..., None]
            sand_bgr = np.array([92.0, 152.0, 206.0], dtype=np.float32)
            out = np.clip(
                out.astype(np.float32) * trans_d + sand_bgr * (1.0 - trans_d), 0, 255
            ).astype(np.uint8)

        # 4. Slanted Rain Streaks + Subtle Contrast Drop
        if cfg.rain > 0.01:
            rain_layer = np.zeros((h, w), dtype=np.uint8)
            num_drops = int(140 + 480 * cfg.rain)
            xs = self._rng.integers(0, w, size=num_drops)
            ys = self._rng.integers(0, h, size=num_drops)
            length = int(12 + 22 * cfg.rain)
            slant = int(3 + 6 * cfg.rain)
            for x0, y0 in zip(xs, ys):
                cv2.line(
                    rain_layer,
                    (int(x0), int(y0)),
                    (int(x0 + slant), int(y0 + length)),
                    int(165 + 80 * cfg.rain),
                    1,
                    cv2.LINE_AA,
                )
            rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0)
            rain_bgr = cv2.cvtColor(rain_layer, cv2.COLOR_GRAY2BGR)
            # Slight wet overcast tint + blend streaks
            out = cv2.addWeighted(out, 1.0 - 0.14 * cfg.rain, np.full_like(out, (150, 145, 140)), 0.14 * cfg.rain, 0)
            out = cv2.addWeighted(out, 1.0, rain_bgr, 0.55 * cfg.rain, 0)

        # 5. Multi-scale Drifting Snowflakes
        if cfg.snow > 0.01:
            snow_layer = np.zeros((h, w), dtype=np.uint8)
            num_flakes = int(120 + 420 * cfg.snow)
            xs = self._rng.integers(0, w, size=num_flakes)
            ys = self._rng.integers(0, h, size=num_flakes)
            radii = self._rng.integers(1, 4, size=num_flakes)
            for x0, y0, r in zip(xs, ys, radii):
                cv2.circle(snow_layer, (int(x0), int(y0)), int(r), 235, -1, cv2.LINE_AA)
            snow_layer = cv2.GaussianBlur(snow_layer, (3, 3), 0)
            snow_bgr = cv2.cvtColor(snow_layer, cv2.COLOR_GRAY2BGR)
            out = cv2.addWeighted(out, 1.0 - 0.16 * cfg.snow, np.full_like(out, (230, 228, 224)), 0.16 * cfg.snow, 0)
            out = cv2.addWeighted(out, 1.0, snow_bgr, 0.72 * cfg.snow, 0)

        # 6. Train Cab Vibration / Rail-Joint Shock + Directional Blur
        if cfg.vibration > 0.01:
            amp = 8.0 * cfg.vibration
            dx = amp * math.sin(frame_index * 1.9)
            dy = amp * 0.75 * math.cos(frame_index * 2.7)
            mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            ksize = int(3 + 8 * cfg.vibration)
            if ksize % 2 == 0:
                ksize += 1
            kernel = np.zeros((ksize, ksize), dtype=np.float32)
            kernel[ksize // 2, :] = 1.0 / ksize
            out = cv2.filter2D(out, -1, kernel)

        return out