from __future__ import annotations

from collections.abc import Mapping

from .models import CameraRole, DirectorDecision, PaintballTelemetry, Team


class PaintballDirectorStateMachine:
    """
    Multi-camera auto-director for Xball 5v5 Paintball.

    Camera rules:
    1. Breakout (0..breakout_duration_s): Split-screen view of both teams leaving bases
       (falls back to WIDE if no split scene is registered).
    2. Post-breakout: Returns to WIDE overview.
    3. Mid-round: Prioritizes Snake action (highest weight), then Bunker duels,
       switching to TEAM_A / TEAM_B side cameras when one side dominates action,
       or WIDE when action is balanced across both flanks.
    4. Anti-ping-pong governor: Enforces min_hold_s between camera cuts.
    """

    def __init__(
        self,
        breakout_duration_s: float = 5.0,
        min_hold_s: float = 2.5,
        side_switch_margin: float = 0.20,
        snake_weight: float = 1.5,
        bunker_weight: float = 1.1,
    ) -> None:
        self.breakout_duration_s = breakout_duration_s
        self.min_hold_s = min_hold_s
        self.side_switch_margin = side_switch_margin
        self.snake_weight = snake_weight
        self.bunker_weight = bunker_weight

        self._current_role: CameraRole | None = None
        self._last_switch_s: float = -1e9

    def decide(
        self,
        telemetry: PaintballTelemetry,
        scenes: Mapping[CameraRole, str],
    ) -> DirectorDecision:
        now = telemetry.round_elapsed_s
        wide_scene = scenes.get(CameraRole.WIDE) or next(iter(scenes.values()))

        # 1. Breakout Split View (0..5s)
        if telemetry.is_breakout:
            target_role = (
                CameraRole.SPLIT_BREAKOUT
                if CameraRole.SPLIT_BREAKOUT in scenes
                else CameraRole.WIDE
            )
            scene_id = scenes.get(target_role, wide_scene)
            if self._current_role != target_role:
                self._current_role = target_role
                self._last_switch_s = now
            return DirectorDecision(
                role=target_role,
                scene_id=scene_id,
                confidence=0.98,
                reason="Breakout: split view of both teams leaving bases",
                camera_scores={target_role.value: 1.0},
            )

        # 2. Buzzer / Round End -> show winning side or wide
        if telemetry.buzzer_triggered_by is not None:
            target_role = (
                CameraRole.TEAM_B
                if telemetry.buzzer_triggered_by == Team.TEAM_A and CameraRole.TEAM_B in scenes
                else CameraRole.TEAM_A
                if telemetry.buzzer_triggered_by == Team.TEAM_B and CameraRole.TEAM_A in scenes
                else CameraRole.WIDE
            )
            scene_id = scenes.get(target_role, wide_scene)
            self._current_role = target_role
            self._last_switch_s = now
            return DirectorDecision(
                role=target_role,
                scene_id=scene_id,
                confidence=1.0,
                reason=f"Buzzer pressed by {telemetry.buzzer_triggered_by.value}!",
                camera_scores={target_role.value: 1.0},
            )

        # 3. Compute camera scores using Snake > Bunker priority
        zone_boost = (
            telemetry.snake_intensity * self.snake_weight
            + telemetry.bunker_intensity * self.bunker_weight
        )
        act_a = telemetry.camera_activity.get(CameraRole.TEAM_A, 0.0)
        act_b = telemetry.camera_activity.get(CameraRole.TEAM_B, 0.0)
        act_wide = telemetry.camera_activity.get(CameraRole.WIDE, 0.5)

        score_a = act_a * (1.0 + 0.5 * zone_boost) if CameraRole.TEAM_A in scenes else 0.0
        score_b = act_b * (1.0 + 0.5 * zone_boost) if CameraRole.TEAM_B in scenes else 0.0
        score_wide = max(0.45, act_wide)

        scores = {
            CameraRole.WIDE.value: round(score_wide, 3),
            CameraRole.TEAM_A.value: round(score_a, 3),
            CameraRole.TEAM_B.value: round(score_b, 3),
        }

        # Pick best candidate
        if score_a > score_b + self.side_switch_margin and score_a > score_wide:
            candidate = CameraRole.TEAM_A
            reason = "Snake/Bunker action on Team A side"
        elif score_b > score_a + self.side_switch_margin and score_b > score_wide:
            candidate = CameraRole.TEAM_B
            reason = "Snake/Bunker action on Team B side"
        else:
            candidate = CameraRole.WIDE
            reason = (
                "Post-breakout wide overview"
                if now - self.breakout_duration_s < 3.0
                else "Balanced field action: wide overview"
            )

        # 4. Anti-ping-pong hold check (allow immediate exit from SPLIT_BREAKOUT)
        if (
            self._current_role is not None
            and self._current_role != CameraRole.SPLIT_BREAKOUT
            and candidate != self._current_role
            and (now - self._last_switch_s) < self.min_hold_s
        ):
            held_role = self._current_role
            return DirectorDecision(
                role=held_role,
                scene_id=scenes.get(held_role, wide_scene),
                confidence=0.85,
                reason=f"Holding {held_role.value} (min_hold_s={self.min_hold_s}s)",
                camera_scores=scores,
            )

        if candidate != self._current_role:
            self._current_role = candidate
            self._last_switch_s = now

        return DirectorDecision(
            role=candidate,
            scene_id=scenes.get(candidate, wide_scene),
            confidence=0.92,
            reason=reason,
            camera_scores=scores,
        )
