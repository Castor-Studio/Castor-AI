from __future__ import annotations

from collections.abc import Sequence
import time

import cv2
from castostudio_ai_core import AiModule, SceneDecision, SessionContext, Source

from .detector import PaintballYoloDetector
from .director import PaintballDirectorStateMachine
from .fixed_detector import FixedCameraDetector
from .models import CameraRole, DirectorDecision, PaintballTelemetry
from .rules import PaintballGameEngine

__all__ = ["PaintballModule"]


class PaintballModule(AiModule):
    """
    CastoStudio Paintball (Xball 5v5) Broadcast & Auto-Director AI Module.

    Supports:
    - 1 wide camera + 2 team-side cameras (+ optional split_breakout scene)
    - Fixed club camera mode (Median BG subtraction) or YOLO mode
    - Breakout split-screen (0..5s) -> wide overview -> Snake/Bunker side cuts
    - 5v5 roster tracking, out-of-bounds elimination, buzzer win, referee filtering
    """

    def __init__(self) -> None:
        self._detector: PaintballYoloDetector | FixedCameraDetector | None = None
        self._engine: PaintballGameEngine | None = None
        self._director: PaintballDirectorStateMachine | None = None
        self._start_time_s: float = 0.0
        self._last_scene_id: str | None = None
        self._last_telemetry: PaintballTelemetry | None = None
        self._last_decision: DirectorDecision | None = None
        self._caps: dict[CameraRole, cv2.VideoCapture] = {}

    @property
    def last_telemetry(self) -> PaintballTelemetry | None:
        return self._last_telemetry

    @property
    def last_decision(self) -> DirectorDecision | None:
        return self._last_decision

    async def start(self, context: SessionContext) -> None:
        breakout_s = float(context.config.get("breakout_duration_s", 5.0))
        min_hold_s = float(context.config.get("min_hold_s", 2.5))
        conf = float(context.config.get("conf_threshold", 0.35))
        model_path = context.config.get("model_path", "yolov8n.pt")
        detector_mode = context.config.get("detector_mode", "yolo").lower()

        if detector_mode == "fixed":
            bleachers_y = float(context.config.get("bleachers_max_y", 0.095))
            self._detector = FixedCameraDetector(bleachers_max_y=bleachers_y)
        else:
            self._detector = PaintballYoloDetector(model_path=model_path, conf_threshold=conf)
        self._engine = PaintballGameEngine(
            breakout_duration_s=breakout_s,
            require_prior_in_field=True,
        )
        self._director = PaintballDirectorStateMachine(
            breakout_duration_s=breakout_s,
            min_hold_s=min_hold_s,
        )
        self._start_time_s = time.monotonic()
        self._last_scene_id = None

    def _map_sources(self, sources: Sequence[Source]) -> tuple[dict[CameraRole, str], dict[CameraRole, str]]:
        scenes: dict[CameraRole, str] = {}
        urls: dict[CameraRole, str] = {}
        for idx, src in enumerate(sources):
            role_hint = (src.metadata.get("role") or src.label or "").lower()
            if "split" in role_hint:
                role = CameraRole.SPLIT_BREAKOUT
            elif "wide" in role_hint or "large" in role_hint:
                role = CameraRole.WIDE
            elif "team_a" in role_hint or "left" in role_hint or "a" == role_hint:
                role = CameraRole.TEAM_A
            elif "team_b" in role_hint or "right" in role_hint or "b" == role_hint:
                role = CameraRole.TEAM_B
            elif idx == 0:
                role = CameraRole.WIDE
            elif idx == 1:
                role = CameraRole.TEAM_A
            elif idx == 2:
                role = CameraRole.TEAM_B
            else:
                role = CameraRole.SPLIT_BREAKOUT

            scenes[role] = src.scene_id
            if src.url:
                urls[role] = src.url

        return scenes, urls

    async def analyze_sources(self, sources: Sequence[Source]) -> SceneDecision | None:
        if not sources or self._detector is None or self._engine is None or self._director is None:
            return None

        scenes, urls = self._map_sources(sources)
        elapsed_s = time.monotonic() - self._start_time_s

        wide_detections = []
        camera_activity: dict[CameraRole, float] = {}

        for role, url in urls.items():
            cap = self._caps.get(role)
            if cap is None:
                cap = cv2.VideoCapture(url)
                self._caps[role] = cap
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            dets = self._detector.detect_frame(frame, classify_zones=(role == CameraRole.WIDE))
            camera_activity[role] = self._detector.compute_activity_score(dets)
            if role == CameraRole.WIDE:
                wide_detections = dets

        telemetry = self._engine.step(
            timestamp_s=elapsed_s,
            detections=wide_detections,
            camera_activity=camera_activity,
        )
        decision = self._director.decide(telemetry, scenes)
        self._last_telemetry = telemetry
        self._last_decision = decision

        if decision.scene_id == self._last_scene_id:
            return None

        self._last_scene_id = decision.scene_id
        return SceneDecision(scene_id=decision.scene_id, confidence=decision.confidence)

    async def stop(self) -> None:
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()
        self._detector = None
        self._engine = None
        self._director = None
