"""
RailSight — Phase 2 Upgraded ONNX Perception Engine (Zero PyTorch Dependency).
Upgrades over Phase 1:
  - Fast 960px working frame for segmentation & rendering (4x fewer pixels on 1080p videos).
  - Foveated Horizon-ROI cropping directly from full-res source frame for distant Signal detection.
  - Separate confidence thresholds for track masks vs. hazard obstacles.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

from .schemas import Detection, FramePerception, SegOutput, SignalOutput


def _create_ort_session(onnx_path: Path, threads: int = 4) -> ort.InferenceSession:
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1

    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _load_meta(onnx_path: Path) -> dict:
    meta_path = onnx_path.with_suffix(".meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {meta_path}. Re-run scripts/export_onnx.py first."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _letterbox(
    image_bgr: np.ndarray,
    target_size: int,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, int, int]:
    orig_h, orig_w = image_bgr.shape[:2]
    scale = min(target_size / orig_h, target_size / orig_w)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top = (target_size - new_h) // 2
    bottom = target_size - new_h - top
    left = (target_size - new_w) // 2
    right = target_size - new_w - left

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color
    )

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)
    return np.expand_dims(chw, axis=0), scale, left, top


def _class_aware_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    conf_thresh: float,
    iou_thresh: float,
) -> np.ndarray:
    if len(boxes_xyxy) == 0:
        return np.empty((0,), dtype=np.int64)

    max_wh = 4096.0
    offsets = class_ids.astype(np.float32) * max_wh

    xywh = np.empty_like(boxes_xyxy, dtype=np.float32)
    xywh[:, 0] = boxes_xyxy[:, 0] + offsets
    xywh[:, 1] = boxes_xyxy[:, 1] + offsets
    xywh[:, 2] = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
    xywh[:, 3] = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]

    indices = cv2.dnn.NMSBoxes(
        bboxes=xywh.tolist(),
        scores=scores.tolist(),
        score_threshold=conf_thresh,
        nms_threshold=iou_thresh,
    )
    if len(indices) == 0:
        return np.empty((0,), dtype=np.int64)
    return np.array(indices, dtype=np.int64).reshape(-1)


class RailSegONNX:
    """Pure ONNX Runtime inference for YOLOv8/v11-Seg (Rail + beside_Rail + Obstacles)."""

    def __init__(
        self,
        onnx_path: Path,
        track_conf: float = 0.40,
        obstacle_conf: float = 0.52,
        iou_thresh: float = 0.45,
        mask_thresh: float = 0.50,
        threads: int = 4,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.meta = _load_meta(self.onnx_path)
        self.imgsz: int = int(self.meta["imgsz"])
        self.classes: dict[int, dict] = {
            int(k): v for k, v in self.meta["classes"].items()
        }
        self.num_classes = len(self.classes)

        self.track_conf = track_conf
        self.obstacle_conf = obstacle_conf
        self.base_conf = min(track_conf, obstacle_conf)
        self.iou_thresh = iou_thresh
        self.mask_thresh = mask_thresh

        self.session = _create_ort_session(self.onnx_path, threads=threads)
        self.input_name = self.session.get_inputs()[0].name

    def infer(self, frame_bgr: np.ndarray) -> SegOutput:
        t0 = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]

        inp, scale, pad_left, pad_top = _letterbox(frame_bgr, self.imgsz)
        output0, output1 = self.session.run(None, {self.input_name: inp})

        preds = output0[0].T
        protos = output1[0]
        num_masks, mh, mw = protos.shape

        boxes_cxcywh = preds[:, :4]
        cls_scores = preds[:, 4 : 4 + self.num_classes]
        mask_coeffs = preds[:, 4 + self.num_classes : 4 + self.num_classes + num_masks]

        class_ids = np.argmax(cls_scores, axis=1)
        confidences = cls_scores[np.arange(len(preds)), class_ids]

        valid = confidences >= self.base_conf
        rail_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        beside_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        rail_conf = 0.0
        beside_conf = 0.0
        obstacles: list[Detection] = []

        if not np.any(valid):
            return SegOutput(
                rail_mask=rail_mask,
                beside_rail_mask=beside_mask,
                rail_conf=0.0,
                beside_rail_conf=0.0,
                obstacles=[],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        boxes_v = boxes_cxcywh[valid]
        scores_v = confidences[valid]
        cids_v = class_ids[valid]
        coeffs_v = mask_coeffs[valid]

        boxes_xyxy = np.empty_like(boxes_v)
        boxes_xyxy[:, 0] = boxes_v[:, 0] - boxes_v[:, 2] * 0.5
        boxes_xyxy[:, 1] = boxes_v[:, 1] - boxes_v[:, 3] * 0.5
        boxes_xyxy[:, 2] = boxes_v[:, 0] + boxes_v[:, 2] * 0.5
        boxes_xyxy[:, 3] = boxes_v[:, 1] + boxes_v[:, 3] * 0.5

        keep = _class_aware_nms(
            boxes_xyxy, scores_v, cids_v, self.base_conf, self.iou_thresh
        )
        if len(keep) == 0:
            return SegOutput(
                rail_mask=rail_mask,
                beside_rail_mask=beside_mask,
                rail_conf=0.0,
                beside_rail_conf=0.0,
                obstacles=[],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        boxes_k = boxes_xyxy[keep]
        scores_k = scores_v[keep]
        cids_k = cids_v[keep]
        coeffs_k = coeffs_v[keep]

        # Decode proto masks ONLY for track classes (saves CPU on non-track detections!)
        gain_x = mw / float(self.imgsz)
        gain_y = mh / float(self.imgsz)
        warp_mat = np.array(
            [
                [1.0 / (gain_x * scale), 0.0, -pad_left / scale],
                [0.0, 1.0 / (gain_y * scale), -pad_top / scale],
            ],
            dtype=np.float32,
        )
        protos_flat = protos.reshape(num_masks, -1)

        for i in range(len(keep)):
            cid = int(cids_k[i])
            conf = float(scores_k[i])
            cinfo = self.classes.get(
                cid, {"raw_name": str(cid), "name": str(cid), "role": "other"}
            )
            role = cinfo["role"]
            x1_lb, y1_lb, x2_lb, y2_lb = boxes_k[i]

            if role in ("track_primary", "track_buffer"):
                if conf < self.track_conf:
                    continue
                raw_m = coeffs_k[i] @ protos_flat
                raw_m = 1.0 / (1.0 + np.exp(-np.clip(raw_m, -30.0, 30.0)))
                raw_m = raw_m.reshape(mh, mw)

                px1 = max(0, int(np.floor(x1_lb * gain_x)))
                py1 = max(0, int(np.floor(y1_lb * gain_y)))
                px2 = min(mw, int(np.ceil(x2_lb * gain_x)))
                py2 = min(mh, int(np.ceil(y2_lb * gain_y)))

                cropped_proto = np.zeros((mh, mw), dtype=np.float32)
                if px2 > px1 and py2 > py1:
                    cropped_proto[py1:py2, px1:px2] = raw_m[py1:py2, px1:px2]

                warped = cv2.warpAffine(
                    cropped_proto, warp_mat, (orig_w, orig_h), flags=cv2.INTER_LINEAR
                )
                bin_mask = (warped >= self.mask_thresh).astype(np.uint8) * 255
                if role == "track_primary":
                    rail_mask = cv2.bitwise_or(rail_mask, bin_mask)
                    rail_conf = max(rail_conf, conf)
                else:
                    beside_mask = cv2.bitwise_or(beside_mask, bin_mask)
                    beside_conf = max(beside_conf, conf)
            else:
                if conf < self.obstacle_conf:
                    continue
                ox1 = float(np.clip((x1_lb - pad_left) / scale, 0, orig_w))
                oy1 = float(np.clip((y1_lb - pad_top) / scale, 0, orig_h))
                ox2 = float(np.clip((x2_lb - pad_left) / scale, 0, orig_w))
                oy2 = float(np.clip((y2_lb - pad_top) / scale, 0, orig_h))
                # Ignore degenerate tiny noise boxes
                if (ox2 - ox1) < 10 or (oy2 - oy1) < 10:
                    continue
                obstacles.append(
                    Detection(
                        class_id=cid,
                        raw_name=cinfo["raw_name"],
                        name=cinfo["name"],
                        role=role,
                        confidence=conf,
                        bbox_xyxy=(ox1, oy1, ox2, oy2),
                    )
                )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SegOutput(
            rail_mask=rail_mask,
            beside_rail_mask=beside_mask,
            rail_conf=rail_conf,
            beside_rail_conf=beside_conf,
            obstacles=obstacles,
            latency_ms=latency_ms,
        )


class SignalDetONNX:
    """
    Pure ONNX Runtime inference for 24-class Railway Signals & Wayside Signs.
    Supports Foveated Horizon-ROI cropping from full-res source frames to boost
    small-object accuracy on distant wayside signals with zero extra CPU cost.
    """

    def __init__(
        self,
        onnx_path: Path,
        conf_thresh: float = 0.50,
        iou_thresh: float = 0.45,
        threads: int = 4,
        horizon_roi: Optional[tuple[float, float, float, float]] = (0.10, 0.05, 0.90, 0.78),
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.meta = _load_meta(self.onnx_path)
        self.imgsz: int = int(self.meta["imgsz"])
        self.classes: dict[int, dict] = {
            int(k): v for k, v in self.meta["classes"].items()
        }
        self.num_classes = len(self.classes)

        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.horizon_roi = horizon_roi

        self.session = _create_ort_session(self.onnx_path, threads=threads)
        self.input_name = self.session.get_inputs()[0].name

    def infer(
        self,
        source_frame_bgr: np.ndarray,
        output_scale: float = 1.0,
    ) -> SignalOutput:
        t0 = time.perf_counter()
        src_h, src_w = source_frame_bgr.shape[:2]

        # Foveated Horizon-ROI crop for sharper distant signals on 1080p footage
        if self.horizon_roi is not None:
            rx1, ry1, rx2, ry2 = self.horizon_roi
            cx1 = int(rx1 * src_w)
            cy1 = int(ry1 * src_h)
            cx2 = int(rx2 * src_w)
            cy2 = int(ry2 * src_h)
            roi_img = source_frame_bgr[cy1:cy2, cx1:cx2]
        else:
            cx1, cy1 = 0, 0
            roi_img = source_frame_bgr

        crop_h, crop_w = roi_img.shape[:2]
        inp, scale, pad_left, pad_top = _letterbox(roi_img, self.imgsz)
        (output0,) = self.session.run(None, {self.input_name: inp})

        preds = output0[0].T
        boxes_cxcywh = preds[:, :4]
        cls_scores = preds[:, 4 : 4 + self.num_classes]

        class_ids = np.argmax(cls_scores, axis=1)
        confidences = cls_scores[np.arange(len(preds)), class_ids]

        valid = confidences >= self.conf_thresh
        detections: list[Detection] = []
        if not np.any(valid):
            return SignalOutput(
                detections=[], latency_ms=(time.perf_counter() - t0) * 1000.0
            )

        boxes_v = boxes_cxcywh[valid]
        scores_v = confidences[valid]
        cids_v = class_ids[valid]

        boxes_xyxy = np.empty_like(boxes_v)
        boxes_xyxy[:, 0] = boxes_v[:, 0] - boxes_v[:, 2] * 0.5
        boxes_xyxy[:, 1] = boxes_v[:, 1] - boxes_v[:, 3] * 0.5
        boxes_xyxy[:, 2] = boxes_v[:, 0] + boxes_v[:, 2] * 0.5
        boxes_xyxy[:, 3] = boxes_v[:, 1] + boxes_v[:, 3] * 0.5

        keep = _class_aware_nms(
            boxes_xyxy, scores_v, cids_v, self.conf_thresh, self.iou_thresh
        )
        for idx in keep:
            cid = int(cids_v[idx])
            conf = float(scores_v[idx])
            cinfo = self.classes.get(
                cid, {"raw_name": str(cid), "name": str(cid), "role": "other"}
            )
            if cinfo["role"] == "ignored_backside":
                continue

            x1_lb, y1_lb, x2_lb, y2_lb = boxes_xyxy[idx]
            # Un-letterbox into crop coords -> add ROI offset -> scale to working frame coords
            bx1 = (float(np.clip((x1_lb - pad_left) / scale, 0, crop_w)) + cx1) * output_scale
            by1 = (float(np.clip((y1_lb - pad_top) / scale, 0, crop_h)) + cy1) * output_scale
            bx2 = (float(np.clip((x2_lb - pad_left) / scale, 0, crop_w)) + cx1) * output_scale
            by2 = (float(np.clip((y2_lb - pad_top) / scale, 0, crop_h)) + cy1) * output_scale

            if (bx2 - bx1) < 6 or (by2 - by1) < 6:
                continue

            detections.append(
                Detection(
                    class_id=cid,
                    raw_name=cinfo["raw_name"],
                    name=cinfo["name"],
                    role=cinfo["role"],
                    confidence=conf,
                    bbox_xyxy=(bx1, by1, bx2, by2),
                )
            )

        return SignalOutput(
            detections=detections, latency_ms=(time.perf_counter() - t0) * 1000.0
        )


class DualPerceptionPipeline:
    """
    Runs RailSegONNX on fast working-resolution frames (default 960px wide) and
    SignalDetONNX on foveated Horizon-ROI crops of full-resolution frames.
    """

    def __init__(
        self,
        rail_seg_path: Path,
        signals_path: Optional[Path] = None,
        track_conf: float = 0.40,
        obstacle_conf: float = 0.52,
        sig_conf: float = 0.50,
        seg_stride: int = 2,
        sig_stride: int = 4,
        work_width: int = 960,
        use_horizon_roi: bool = True,
        threads: int = 4,
    ) -> None:
        self.rail_seg = RailSegONNX(
            rail_seg_path,
            track_conf=track_conf,
            obstacle_conf=obstacle_conf,
            threads=threads,
        )
        self.signals: Optional[SignalDetONNX] = None
        roi = (0.10, 0.05, 0.90, 0.78) if use_horizon_roi else None
        if signals_path is not None and Path(signals_path).exists():
            self.signals = SignalDetONNX(
                signals_path,
                conf_thresh=sig_conf,
                threads=threads,
                horizon_roi=roi,
            )

        self.seg_stride = max(1, seg_stride)
        self.sig_stride = max(1, sig_stride)
        self.work_width = work_width

        self._last_seg: Optional[SegOutput] = None
        self._last_sig: SignalOutput = SignalOutput(detections=[], latency_ms=0.0)

    def reset(self) -> None:
        self._last_seg = None
        self._last_sig = SignalOutput(detections=[], latency_ms=0.0)

    def prepare_working_frame(self, source_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        src_h, src_w = source_bgr.shape[:2]
        if self.work_width > 0 and src_w > self.work_width:
            scale = self.work_width / float(src_w)
            work_h = int(round(src_h * scale))
            work_bgr = cv2.resize(
                source_bgr, (self.work_width, work_h), interpolation=cv2.INTER_AREA
            )
            return work_bgr, scale
        return source_bgr, 1.0

    def process_frame(
        self,
        source_bgr: np.ndarray,
        frame_index: int,
    ) -> tuple[np.ndarray, FramePerception]:
        work_bgr, work_scale = self.prepare_working_frame(source_bgr)

        ran_seg = False
        ran_sig = False

        if self._last_seg is None or (frame_index % self.seg_stride == 0):
            self._last_seg = self.rail_seg.infer(work_bgr)
            ran_seg = True

        sig_offset = 1 if (self.seg_stride > 1 and self.sig_stride > 1) else 0
        if self.signals is not None and (
            frame_index == 0 or ((frame_index + sig_offset) % self.sig_stride == 0)
        ):
            # Feed full-res source frame to signal detector so Horizon-ROI stays sharp!
            self._last_sig = self.signals.infer(source_bgr, output_scale=work_scale)
            ran_sig = True

        return work_bgr, FramePerception(
            frame_index=frame_index,
            seg=self._last_seg,
            signals=self._last_sig,
            ran_seg=ran_seg,
            ran_signals=ran_sig,
        )