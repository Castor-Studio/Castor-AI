"""
Live Paintball AI Demo Runner (Xball 5v5)

Run directly on 1, 2, or 3 paintball videos to preview/export the Auto-Director,
Breakout Split-Screen, 5v5 Roster HUD, Snake/Bunker intensity, and Referee filter.

Examples:
  # Single wide video:
  uv run python scripts/demo_paintball.py --wide path/to/wide.mp4 --show

  # Full 3-camera setup (1 wide + 2 team sides) with output MP4:
  uv run python scripts/demo_paintball.py \
      --wide wide.mp4 --team-a team_a.mp4 --team-b team_b.mp4 \
      --out paintball_demo_out.mp4 --show
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from castostudio_ai_paintball.detector import PaintballYoloDetector
from castostudio_ai_paintball.director import PaintballDirectorStateMachine
from castostudio_ai_paintball.fixed_detector import FixedCameraDetector
from castostudio_ai_paintball.hud import (
    compose_split_breakout,
    draw_detections,
    render_paintball_hud,
)
from castostudio_ai_paintball.models import CameraRole
from castostudio_ai_paintball.rules import PaintballGameEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CastoStudio Paintball AI Live Video Demo")
    parser.add_argument("--wide", required=True, help="Path to wide tactical paintball video")
    parser.add_argument("--team-a", default=None, help="Optional path to Team A side camera video")
    parser.add_argument("--team-b", default=None, help="Optional path to Team B side camera video")
    parser.add_argument(
        "--mode",
        choices=("yolo", "fixed"),
        default="yolo",
        help="Detection mode: 'fixed' (Median BG subtraction for static club cameras) or 'yolo'",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO weights path (default: yolov8n.pt)")
    parser.add_argument("--conf", type=float, default=0.22, help="Detection confidence threshold")
    parser.add_argument("--bleachers-y", type=float, default=0.095, help="Top crowd mask ratio in fixed mode")
    parser.add_argument("--start-s", type=float, default=0.0, help="Start timestamp in seconds")
    parser.add_argument("--breakout-s", type=float, default=5.0, help="Breakout split-screen duration (s)")
    parser.add_argument("--out", default=None, help="Optional output .mp4 path")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV preview window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = full video)")
    return parser.parse_args()


def _calibrate_fixed_detector(
    video_path: str,
    bleachers_y: float,
    start_s: float = 0.0,
    window_s: float = 60.0,
) -> FixedCameraDetector:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    lo = max(0, int(max(0.0, start_s - 15.0) * fps))
    hi = min(total - 1, int((start_s + window_s) * fps))
    if hi <= lo:
        lo, hi = 0, max(0, total - 1)
    indices = np.linspace(lo, hi, min(15, max(1, hi - lo + 1)), dtype=int)
    samples = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            samples.append(frame)
    cap.release()
    det = FixedCameraDetector(bleachers_max_y=bleachers_y)
    det.calibrate_background(samples)
    return det


def main() -> None:
    args = parse_args()

    caps: dict[CameraRole, cv2.VideoCapture] = {
        CameraRole.WIDE: cv2.VideoCapture(args.wide),
    }
    if args.team_a:
        caps[CameraRole.TEAM_A] = cv2.VideoCapture(args.team_a)
    if args.team_b:
        caps[CameraRole.TEAM_B] = cv2.VideoCapture(args.team_b)

    if not caps[CameraRole.WIDE].isOpened():
        raise RuntimeError(f"Could not open wide video: {args.wide}")

    fps_src = caps[CameraRole.WIDE].get(cv2.CAP_PROP_FPS) or 30.0
    if args.start_s > 0.0:
        start_frame = int(args.start_s * fps_src)
        for cap in caps.values():
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    target_size = (1280, 720)

    writer = None
    if args.out:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.out, fourcc, fps_src, target_size)

    if args.mode == "fixed":
        detector = _calibrate_fixed_detector(
            args.wide,
            bleachers_y=args.bleachers_y,
            start_s=args.start_s,
        )
    else:
        detector = PaintballYoloDetector(model_path=args.model, conf_threshold=args.conf)
    engine = PaintballGameEngine(breakout_duration_s=args.breakout_s, require_prior_in_field=True)
    director = PaintballDirectorStateMachine(breakout_duration_s=args.breakout_s)

    scenes: dict[CameraRole, str] = {CameraRole.WIDE: "cam_wide"}
    if CameraRole.TEAM_A in caps:
        scenes[CameraRole.TEAM_A] = "cam_team_a"
    if CameraRole.TEAM_B in caps:
        scenes[CameraRole.TEAM_B] = "cam_team_b"
    if CameraRole.TEAM_A in caps and CameraRole.TEAM_B in caps:
        scenes[CameraRole.SPLIT_BREAKOUT] = "cam_split_breakout"

    frame_idx = 0
    print(f"[PaintballDemo] Running on device={detector.device} | fps={fps_src:.1f}")

    try:
        while True:
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break

            t0 = time.perf_counter()
            frames: dict[CameraRole, np.ndarray] = {}
            for role, cap in caps.items():
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames[role] = frame

            if CameraRole.WIDE not in frames:
                break

            timestamp_s = frame_idx / fps_src
            wide_dets = detector.detect_frame(frames[CameraRole.WIDE], classify_zones=True)
            activity: dict[CameraRole, float] = {
                CameraRole.WIDE: detector.compute_activity_score(wide_dets)
            }

            side_dets = {}
            for side_role in (CameraRole.TEAM_A, CameraRole.TEAM_B):
                if side_role in frames:
                    dets = detector.detect_frame(frames[side_role], classify_zones=False)
                    side_dets[side_role] = dets
                    activity[side_role] = detector.compute_activity_score(dets)

            telemetry = engine.step(
                timestamp_s=timestamp_s,
                detections=wide_dets,
                camera_activity=activity,
            )
            decision = director.decide(telemetry, scenes)

            infer_ms = (time.perf_counter() - t0) * 1000.0
            proc_fps = 1000.0 / max(1.0, infer_ms)

            # Compose output frame according to DirectorDecision
            if decision.role == CameraRole.SPLIT_BREAKOUT and CameraRole.TEAM_A in frames and CameraRole.TEAM_B in frames:
                fa = draw_detections(frames[CameraRole.TEAM_A], side_dets.get(CameraRole.TEAM_A, []))
                fb = draw_detections(frames[CameraRole.TEAM_B], side_dets.get(CameraRole.TEAM_B, []))
                base = compose_split_breakout(fa, fb, target_size=target_size)
            elif decision.role in frames:
                dets_to_draw = wide_dets if decision.role == CameraRole.WIDE else side_dets.get(decision.role, [])
                drawn = draw_detections(frames[decision.role], dets_to_draw)
                base = cv2.resize(drawn, target_size)
            else:
                base = cv2.resize(draw_detections(frames[CameraRole.WIDE], wide_dets), target_size)

            final_frame = render_paintball_hud(
                base,
                telemetry=telemetry,
                decision=decision,
                inference_ms=infer_ms,
                fps=proc_fps,
            )

            if writer is not None:
                writer.write(final_frame)

            if args.show:
                cv2.imshow("CastoStudio Paintball AI Demo", final_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
    finally:
        for cap in caps.values():
            cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
        print(f"[PaintballDemo] Finished {frame_idx} frames.")


if __name__ == "__main__":
    main()
