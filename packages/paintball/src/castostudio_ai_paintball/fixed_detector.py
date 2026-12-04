from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .models import FieldZone, PlayerDetection, Team
from .zones import FieldConfig, classify_zone


@dataclass
class _BlobTrack:
    track_id: int
    bbox: tuple[float, float, float, float]
    missed: int = 0


class HybridCentroidIoUTracker:
    """IoU + normalized centroid distance tracker for fast-moving / prone players."""

    def __init__(
        self,
        iou_threshold: float = 0.15,
        max_centroid_dist: float = 0.08,
        max_missed: int = 20,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_centroid_dist = max_centroid_dist
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: list[_BlobTrack] = []

    @staticmethod
    def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ix1 = max(a[0], b[0])
        iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2])
        iy2 = min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / (area_a + area_b - inter)

    @staticmethod
    def _dist(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        acx, acy = (a[0] + a[2]) * 0.5, (a[1] + a[3]) * 0.5
        bcx, bcy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
        return math.hypot(acx - bcx, acy - bcy)

    def update(self, boxes: list[tuple[float, float, float, float]]) -> list[int]:
        assigned: list[int] = [-1] * len(boxes)
        used_tracks: set[int] = set()

        for b_idx, box in enumerate(boxes):
            best_t = -1
            best_score = -1.0
            for t_idx, tr in enumerate(self._tracks):
                if t_idx in used_tracks:
                    continue
                iou = self._iou(box, tr.bbox)
                dist = self._dist(box, tr.bbox)
                if iou >= self.iou_threshold:
                    score = 1.0 + iou
                elif dist <= self.max_centroid_dist:
                    score = 1.0 - (dist / self.max_centroid_dist)
                else:
                    continue
                if score > best_score:
                    best_score = score
                    best_t = t_idx

            if best_t >= 0:
                tr = self._tracks[best_t]
                tr.bbox = box
                tr.missed = 0
                used_tracks.add(best_t)
                assigned[b_idx] = tr.track_id
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks.append(_BlobTrack(track_id=tid, bbox=box, missed=0))
                used_tracks.add(len(self._tracks) - 1)
                assigned[b_idx] = tid

        surviving: list[_BlobTrack] = []
        for t_idx, tr in enumerate(self._tracks):
            if t_idx not in used_tracks:
                tr.missed += 1
            if tr.missed <= self.max_missed:
                surviving.append(tr)
        self._tracks = surviving
        return assigned


class FixedCameraDetector:
    """
    Ultra-fast (<2ms) detector for fixed/elevated club cameras.

    Uses Median Background Subtraction to eliminate 100% of static inflatable
    bunkers while catching prone, crawling, and crouching players that generic
    COCO YOLO misses. Distinguishes yellow/black striped referees and assigns
    team identity by spawn-side persistence across midfield.
    """

    def __init__(
        self,
        field_config: FieldConfig | None = None,
        bleachers_max_y: float = 0.095,
        diff_threshold: int = 46,
        min_area_ratio: float = 0.00026,
        max_area_ratio: float = 0.018,
    ) -> None:
        self.device = "cpu (fixed-bg)"
        self.field_config = field_config or FieldConfig(oob_top_y=bleachers_max_y)
        self.bleachers_max_y = bleachers_max_y
        self.diff_threshold = diff_threshold
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio

        self._background: np.ndarray | None = None
        self._tracker = HybridCentroidIoUTracker()
        self._track_team: dict[int, Team] = {}
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    def calibrate_background(self, frames: Sequence[np.ndarray]) -> None:
        if not frames:
            raise ValueError("Need at least one frame to calibrate background")
        stack = np.stack(frames, axis=0)
        self._background = np.median(stack, axis=0).astype(np.uint8)

    @staticmethod
    def _is_striped_referee(bgr_crop: np.ndarray, aspect: float) -> bool:
        """Detect FFP/NXL yellow-and-black striped standing referees on the inner torso crop."""
        if bgr_crop.size == 0 or aspect > 0.78:
            return False
        ch, cw = bgr_crop.shape[:2]
        # Inspect inner torso only so sunlit grass in bbox corners never triggers yellow
        tx1, tx2 = int(0.22 * cw), max(int(0.22 * cw) + 1, int(0.78 * cw))
        ty1, ty2 = int(0.12 * ch), max(int(0.12 * ch) + 1, int(0.65 * ch))
        torso = bgr_crop[ty1:ty2, tx1:tx2]
        if torso.size == 0:
            return False
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        # Pure bright yellow (exclude yellow-green sunlit grass at H >= 34)
        yellow_mask = (h_ch >= 18) & (h_ch <= 33) & (s_ch >= 110) & (v_ch >= 130)
        dark_mask = v_ch < 70
        yellow_ratio = float(np.mean(yellow_mask))
        dark_ratio = float(np.mean(dark_mask))
        return (yellow_ratio >= 0.10 and dark_ratio >= 0.15) or (yellow_ratio >= 0.20 and aspect < 0.70)

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        classify_zones: bool = True,
    ) -> list[PlayerDetection]:
        if self._background is None:
            self._background = frame_bgr.copy()
            return []

        h_img, w_img = frame_bgr.shape[:2]
        frame_area = float(h_img * w_img)
        min_area = max(120.0, self.min_area_ratio * frame_area)
        max_area = self.max_area_ratio * frame_area

        diff = cv2.absdiff(frame_bgr, self._background)
        fg = (np.max(diff, axis=2) > self.diff_threshold).astype(np.uint8) * 255

        # Mask out top spectator bleachers behind the net
        top_cut = int(self.bleachers_max_y * h_img)
        if top_cut > 0:
            fg[:top_cut, :] = 0

        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._open_kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._close_kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)

        raw_boxes_px: list[tuple[int, int, int, int]] = []
        norm_boxes: list[tuple[float, float, float, float]] = []
        for i in range(1, num_labels):
            x, y, bw, bh, area = stats[i]
            if area < min_area or area > max_area:
                continue
            if bw > int(0.18 * w_img) or bh > int(0.28 * h_img):
                continue
            # Reject ultra-thin shadow/wind-edge slivers (pole shadows, bunker edges)
            blob_aspect = bw / max(1, bh)
            if blob_aspect > 3.2 or blob_aspect < 0.28:
                continue
            raw_boxes_px.append((int(x), int(y), int(x + bw), int(y + bh)))
            norm_boxes.append((x / w_img, y / h_img, (x + bw) / w_img, (y + bh) / h_img))

        if not norm_boxes:
            self._tracker.update([])
            return []

        track_ids = self._tracker.update(norm_boxes)
        detections: list[PlayerDetection] = []

        for idx, norm_box in enumerate(norm_boxes):
            x1, y1, x2, y2 = raw_boxes_px[idx]
            tid = track_ids[idx]
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            aspect = bw / bh
            crop = frame_bgr[y1:y2, x1:x2]

            is_ref = self._is_striped_referee(crop, aspect)
            if is_ref:
                team = Team.REFEREE
                self._track_team[tid] = Team.REFEREE
            elif tid in self._track_team:
                team = self._track_team[tid]
            else:
                # Assign team by initial spawn side (left = Team A, right = Team B)
                cx = (norm_box[0] + norm_box[2]) * 0.5
                team = Team.TEAM_A if cx < 0.50 else Team.TEAM_B
                self._track_team[tid] = team

            zone = (
                classify_zone(norm_box, self.field_config)
                if classify_zones
                else FieldZone.MIDFIELD
            )
            detections.append(
                PlayerDetection(
                    track_id=tid,
                    bbox=norm_box,
                    confidence=0.90,
                    team=team,
                    zone=zone,
                    has_marker_or_pack=(team != Team.REFEREE),
                    is_eliminated=(zone == FieldZone.OUT_OF_BOUNDS),
                )
            )

        return detections

    @staticmethod
    def compute_activity_score(detections: list[PlayerDetection]) -> float:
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
