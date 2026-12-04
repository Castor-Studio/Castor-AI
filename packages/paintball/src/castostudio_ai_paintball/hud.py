from __future__ import annotations

import cv2
import numpy as np

from .models import (
    CameraRole,
    DirectorDecision,
    PaintballTelemetry,
    PlayerDetection,
    Team,
)


def compose_split_breakout(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    target_size: tuple[int, int] = (1280, 720),
) -> np.ndarray:
    """Create a 50/50 side-by-side split-screen view for the Xball Breakout."""
    w, h = target_size
    half_w = w // 2
    left = cv2.resize(frame_a, (half_w, h))
    right = cv2.resize(frame_b, (w - half_w, h))

    canvas = np.hstack([left, right])
    cv2.line(canvas, (half_w, 0), (half_w, h), (255, 255, 255), 3)

    cv2.putText(canvas, "CAM TEAM A - BREAKOUT", (20, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 120, 255), 2)
    cv2.putText(canvas, "CAM TEAM B - BREAKOUT", (half_w + 20, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 180, 60), 2)
    return canvas


def draw_detections(
    frame: np.ndarray,
    detections: list[PlayerDetection],
) -> np.ndarray:
    """Draw player/referee bounding boxes and zone labels on a BGR frame."""
    out = frame.copy()
    h_img, w_img = out.shape[:2]

    for det in detections:
        x1 = int(det.bbox[0] * w_img)
        y1 = int(det.bbox[1] * h_img)
        x2 = int(det.bbox[2] * w_img)
        y2 = int(det.bbox[3] * h_img)

        if det.team == Team.REFEREE:
            color = (0, 220, 255)  # Yellow
            label = f"REF #{det.track_id}"
        elif det.is_eliminated:
            color = (140, 140, 140)
            label = f"OUT #{det.track_id}"
        elif det.team == Team.TEAM_A:
            color = (60, 80, 255)  # Red-Orange (BGR)
            label = f"A #{det.track_id} [{det.zone.value}]"
        elif det.team == Team.TEAM_B:
            color = (255, 160, 40)  # Blue-Cyan (BGR)
            label = f"B #{det.track_id} [{det.zone.value}]"
        else:
            color = (200, 200, 200)
            label = f"? #{det.track_id}"

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
        )
    return out


def render_paintball_hud(
    frame: np.ndarray,
    telemetry: PaintballTelemetry,
    decision: DirectorDecision,
    inference_ms: float = 0.0,
    fps: float = 0.0,
) -> np.ndarray:
    """Render TV broadcast scoreboard, director badge, action alerts, and WorkerStats metrics."""
    out = frame.copy()
    h, w = out.shape[:2]

    # 1. Top Broadcast Scoreboard Bar
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 64), (18, 18, 24), -1)
    out = cv2.addWeighted(overlay, 0.78, out, 0.22, 0)

    # Team A (Left)
    cv2.putText(out, "TEAM A", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 100, 255), 2)
    for i in range(5):
        cx = 145 + i * 24
        if i < telemetry.team_a_alive:
            cv2.circle(out, (cx, 33), 8, (80, 100, 255), -1)
        else:
            cv2.circle(out, (cx, 33), 8, (100, 100, 110), 2)
    cv2.putText(out, f"({telemetry.team_a_alive})", (275, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    # Center Clock & Mode
    mins = int(telemetry.round_elapsed_s) // 60
    secs = int(telemetry.round_elapsed_s) % 60
    status = "ROUND OVER" if telemetry.round_over else ("BREAKOUT" if telemetry.is_breakout else "XBALL 5v5")
    center_txt = f"{status}  {mins:02d}:{secs:02d}"
    text_size = cv2.getTextSize(center_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0]
    cv2.putText(out, center_txt, ((w - text_size[0]) // 2, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2)

    # Team B (Right)
    cv2.putText(out, f"({telemetry.team_b_alive})", (w - 315, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    for i in range(5):
        cx = w - 260 + i * 24
        if i < telemetry.team_b_alive:
            cv2.circle(out, (cx, 33), 8, (255, 170, 50), -1)
        else:
            cv2.circle(out, (cx, 33), 8, (100, 100, 110), 2)
    cv2.putText(out, "TEAM B", (w - 125, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 170, 50), 2)

    # 2. On-Air Camera & Director Reason Badge (Top-Left)
    cam_label = f"ON AIR: {decision.role.value.upper()}"
    cv2.rectangle(out, (16, 76), (480, 128), (22, 26, 36), -1)
    cv2.rectangle(out, (16, 76), (480, 128), (0, 200, 120), 2)
    cv2.putText(out, cam_label, (28, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 230, 140), 2)
    cv2.putText(out, decision.reason[:48], (28, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 220), 1)

    # 3. Action Alert Banner
    alert_text = None
    alert_color = (0, 140, 255)
    if telemetry.buzzer_triggered_by is not None:
        alert_text = f"BUZZER! {telemetry.buzzer_triggered_by.value.upper()} WINS!"
        alert_color = (0, 220, 100)
    elif telemetry.snake_intensity >= 0.5:
        alert_text = "SNAKE BATTLE"
        alert_color = (0, 100, 255)
    elif telemetry.bunker_intensity >= 0.4:
        alert_text = "BUNKER DUEL"
        alert_color = (0, 180, 255)

    if alert_text:
        cv2.rectangle(out, (w // 2 - 150, 76), (w // 2 + 150, 110), alert_color, -1)
        ts = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0]
        cv2.putText(out, alert_text, ((w - ts[0]) // 2, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # 4. WorkerStats Metrics Panel (Bottom-Right)
    panel_x1, panel_y1 = w - 270, h - 125
    cv2.rectangle(out, (panel_x1, panel_y1), (w - 12, h - 12), (18, 18, 24), -1)
    cv2.rectangle(out, (panel_x1, panel_y1), (w - 12, h - 12), (80, 90, 110), 1)
    lines = [
        f"Snake Intensity : {telemetry.snake_intensity:.2f}",
        f"Bunker Intensity: {telemetry.bunker_intensity:.2f}",
        f"Referees Ignored: {telemetry.referees_detected}",
        f"Infer / FPS     : {inference_ms:.1f}ms | {fps:.1f}",
    ]
    for idx, line in enumerate(lines):
        cv2.putText(
            out,
            line,
            (panel_x1 + 10, panel_y1 + 24 + idx * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 220, 240),
            1,
        )

    return out
