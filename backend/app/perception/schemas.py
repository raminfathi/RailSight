"""Typed data structures for RailSight perception outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Detection:
    """Single detected object (hazard obstacle or wayside signal/sign)."""
    class_id: int
    raw_name: str
    name: str
    role: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # (x1, y1, x2, y2) in original image pixels
    # Optional pixel mask (H, W) uint8 (0/255) for segmentation instances if needed
    mask: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def bottom_center(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, y2)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


@dataclass
class SegOutput:
    """Output of the Rail & Obstacle segmentation model."""
    rail_mask: np.ndarray          # (H, W) uint8, 0 or 255
    beside_rail_mask: np.ndarray   # (H, W) uint8, 0 or 255
    rail_conf: float
    beside_rail_conf: float
    obstacles: list[Detection]     # All non-track detections (hazards)
    latency_ms: float


@dataclass
class SignalOutput:
    """Output of the 24-class Railway Signal & Wayside Sign detector."""
    detections: list[Detection]
    latency_ms: float


@dataclass
class FramePerception:
    """Combined perception result for a single video frame."""
    frame_index: int
    seg: SegOutput
    signals: SignalOutput
    ran_seg: bool
    ran_signals: bool