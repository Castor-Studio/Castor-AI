from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .classifier import classify_torso_hsv, is_referee_uniform_hsv
from .models import FieldZone, PlayerDetection, Team
from .zones import FieldConfig, classify_zone


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


@dataclass
class _Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    missed: int = 0


class SimpleIoUTracker:
    """Zero-dependency IoU tracker for deterministic multi-object ID persistence."""

    def __init__(self, iou_threshold: float = 0.25, max_missed: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: list[_Track] = []

    def update(self, boxes: list[tuple[float, float, float, float]]) -> list[int]:
        assigned_ids: list[int] = [-1] * len(boxes)
        used_tracks: set[int] = set()

        for b_idx, box in enumerate(boxes):
            best_t_idx = -1
            best_iou = self.iou_threshold
            for t_idx, tr in enumerate(self._tracks):
                if t_idx in used_tracks:
                    continue
                score = _iou(box, tr.bbox)
                if score > best_iou:
                    best_iou = score
                    best_t_idx = t_idx

            if best_t_idx >= 0:
                tr = self._tracks[best_t_idx]
                tr.bbox = box
                tr.missed = 0
                used_tracks.add(best_t_idx)
                assigned_ids[b_idx] = tr.track_id
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks.append(_Track(track_id=tid, bbox=box, missed=0))
                used_tracks.add(len(self._tracks) - 1)
                assigned_ids[b_idx] = tid

        # Age unmatched tracks
        surviving: list[_Track] = []
        for t_idx, tr in enumerate(self._tracks):
            if t_idx not in used_tracks:
                tr.missed += 1
            if tr.missed <= self.max_missed:
                surviving.append(tr)
        self._tracks = surviving
        return assigned_ids


class PaintballYoloDetector:
    """YOLOv8 person detector + IoU tracker + HSV team/referee classifier."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.22,
        field_config: FieldConfig | None = None,
        team_a_hue: float | None = None,
        team_b_hue: float | None = None,
    ) -> None:
        self.device = select_device()
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.field_config = field_config or FieldConfig()
        self.team_a_hue = team_a_hue
        self.team_b_hue = team_b_hue
        self._tracker = SimpleIoUTracker()
        self._left_hues: list[float] = []
        self._right_hues: list[float] = []
        self._track_team_votes: dict[int, list[Team]] = {}
        # Warmup MPS/CUDA kernels once so live FPS isn't skewed by first-frame compilation
        self.model.predict(
            np.zeros((360, 640, 3), dtype=np.uint8),
            classes=[0],
            conf=self.conf_threshold,
            max_det=20,
            imgsz=640,
            verbose=False,
            device=self.device,
        )

    def _extract_torso_hsv(
        self, frame_bgr: np.ndarray, bbox_px: tuple[int, int, int, int]
    ) -> np.ndarray:
        h_img, w_img = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_px
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        tx1 = max(0, min(w_img - 1, int(x1 + 0.25 * bw)))
        tx2 = max(tx1 + 1, min(w_img, int(x1 + 0.75 * bw)))
        ty1 = max(0, min(h_img - 1, int(y1 + 0.18 * bh)))
        ty2 = max(ty1 + 1, min(h_img, int(y1 + 0.55 * bh)))

        roi_bgr = frame_bgr[ty1:ty2, tx1:tx2]
        if roi_bgr.size == 0:
            return np.empty((0, 0, 3), dtype=np.uint8)
        return cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    def _maybe_calibrate_team_hues(
        self, hsv_roi: np.ndarray, norm_cx: float, has_marker: bool
    ) -> None:
        if not has_marker or hsv_roi.size == 0 or is_referee_uniform_hsv(hsv_roi):
            return
        h_med = float(np.median(hsv_roi[:, :, 0]))
        if norm_cx < 0.35 and len(self._left_hues) < 40:
            self._left_hues.append(h_med)
            if self.team_a_hue is None and len(self._left_hues) >= 3:
                self.team_a_hue = float(np.median(self._left_hues))
        elif norm_cx > 0.65 and len(self._right_hues) < 40:
            self._right_hues.append(h_med)
            if self.team_b_hue is None and len(self._right_hues) >= 3:
                self.team_b_hue = float(np.median(self._right_hues))

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        classify_zones: bool = True,
    ) -> list[PlayerDetection]:
        h_img, w_img = frame_bgr.shape[:2]
        results = self.model.predict(
            frame_bgr,
            classes=[0],
            conf=self.conf_threshold,
            max_det=20,
            imgsz=640,
            verbose=False,
            device=self.device,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            self._tracker.update([])
            return []

        boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()

        # Filter out inflatable bunker / structure false positives before tracking
        valid_indices: list[int] = []
        norm_boxes: list[tuple[float, float, float, float]] = []
        for idx, (x1, y1, x2, y2) in enumerate(boxes_xyxy):
            nx1 = float(np.clip(x1 / w_img, 0.0, 1.0))
            ny1 = float(np.clip(y1 / h_img, 0.0, 1.0))
            nx2 = float(np.clip(x2 / w_img, 0.0, 1.0))
            ny2 = float(np.clip(y2 / h_img, 0.0, 1.0))
            nw = nx2 - nx1
            nh = ny2 - ny1
            area = nw * nh
            aspect = nw / max(1e-6, nh) * (w_img / max(1, h_img))
            conf = float(confs[idx])

            # Structures/bunkers are either huge, very wide, or low-conf horizontal blobs
            if nw > 0.30 or nh > 0.55 or area > 0.12:
                continue
            if nh < 0.025 or nw < 0.01:
                continue
            if aspect > 1.35 and conf < 0.45:
                continue
            if aspect > 1.05 and conf < 0.30:
                continue

            valid_indices.append(idx)
            norm_boxes.append((nx1, ny1, nx2, ny2))

        if not norm_boxes:
            self._tracker.update([])
            return []

        track_ids = self._tracker.update(norm_boxes)
        detections: list[PlayerDetection] = []

        for out_idx, norm_box in enumerate(norm_boxes):
            orig_idx = valid_indices[out_idx]
            x1, y1, x2, y2 = (int(v) for v in boxes_xyxy[orig_idx])
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            aspect = bw / bh

            hsv_roi = self._extract_torso_hsv(frame_bgr, (x1, y1, x2, y2))

            # Only high-vis yellow upright silhouettes are auto-flagged as unarmed referees;
            # black/white jerseys are common for players, so we do NOT flip them to REFEREE.
            is_yellow_ref = False
            if hsv_roi.size > 0 and aspect < 0.55:
                h_med = float(np.median(hsv_roi[:, :, 0]))
                s_med = float(np.median(hsv_roi[:, :, 1]))
                v_med = float(np.median(hsv_roi[:, :, 2]))
                is_yellow_ref = (18.0 <= h_med <= 38.0 and s_med >= 95.0 and v_med >= 110.0)

            has_marker_or_pack = not is_yellow_ref

            norm_cx = (norm_box[0] + norm_box[2]) * 0.5
            self._maybe_calibrate_team_hues(hsv_roi, norm_cx, has_marker_or_pack)

            raw_team = classify_torso_hsv(
                hsv_roi,
                has_marker_or_pack=has_marker_or_pack,
                team_a_hue=self.team_a_hue,
                team_b_hue=self.team_b_hue,
            )

            # Fallback side-based assignment if jersey is dark/neutral and still UNKNOWN
            if raw_team == Team.UNKNOWN and has_marker_or_pack:
                raw_team = Team.TEAM_A if norm_cx < 0.5 else Team.TEAM_B

            tid = track_ids[out_idx]
            votes = self._track_team_votes.setdefault(tid, [])
            if raw_team in (Team.TEAM_A, Team.TEAM_B, Team.REFEREE):
                votes.append(raw_team)
                if len(votes) > 15:
                    votes.pop(0)
            # Majority vote over track history prevents 1-frame flips to REFEREE
            team = max(set(votes), key=votes.count) if votes else raw_team

            zone = (
                classify_zone(norm_box, self.field_config)
                if classify_zones
                else FieldZone.MIDFIELD
            )
            detections.append(
                PlayerDetection(
                    track_id=tid,
                    bbox=norm_box,
                    confidence=float(confs[orig_idx]),
                    team=team,
                    zone=zone,
                    has_marker_or_pack=has_marker_or_pack,
                    is_eliminated=(zone == FieldZone.OUT_OF_BOUNDS),
                )
            )

        return detections

    @staticmethod
    def compute_activity_score(detections: list[PlayerDetection]) -> float:
        """Compute camera action intensity prioritizing Snake > Bunker > active players."""
        score = 0.0
        for det in detections:
            if det.team == Team.REFEREE or det.is_eliminated:
                continue
            if det.zone == FieldZone.SNAKE:
                score += 0.40
            elif det.zone == FieldZone.BUNKER_CENTER:
                score += 0.28
            else:
                score += 0.15
        return min(1.0, score)
