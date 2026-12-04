from __future__ import annotations

from collections.abc import Sequence

from .models import (
    CameraRole,
    FieldZone,
    GameEvent,
    PaintballTelemetry,
    PlayerDetection,
    Team,
)


class PaintballGameEngine:
    """
    Xball 5v5 game state machine.

    Tracks alive player counts per team, out-of-bounds eliminations,
    opponent buzzer wins, and zone action intensity (Snake & Bunker).
    """

    def __init__(
        self,
        players_per_team: int = 5,
        breakout_duration_s: float = 5.0,
        exit_confirm_frames: int = 3,
        buzzer_confirm_frames: int = 12,
        require_prior_in_field: bool = False,
    ) -> None:
        self.players_per_team = players_per_team
        self.breakout_duration_s = breakout_duration_s
        self.exit_confirm_frames = max(1, exit_confirm_frames)
        self.buzzer_confirm_frames = max(1, buzzer_confirm_frames)
        self.require_prior_in_field = require_prior_in_field

        self.team_a_alive = players_per_team
        self.team_b_alive = players_per_team
        self.round_over = False
        self.winner: Team | None = None
        self.buzzer_triggered_by: Team | None = None

        self._seen_in_field: set[int] = set()
        self._eliminated_ids: set[int] = set()
        self._oob_streak: dict[int, int] = {}
        self._buzzer_streak: dict[int, int] = {}
        self._events: list[GameEvent] = []

    def reset(self) -> None:
        self.team_a_alive = self.players_per_team
        self.team_b_alive = self.players_per_team
        self.round_over = False
        self.winner = None
        self.buzzer_triggered_by = None
        self._seen_in_field.clear()
        self._eliminated_ids.clear()
        self._oob_streak.clear()
        self._buzzer_streak.clear()
        self._events.clear()

    def step(
        self,
        timestamp_s: float,
        detections: Sequence[PlayerDetection],
        camera_activity: dict[CameraRole, float] | None = None,
    ) -> PaintballTelemetry:
        is_breakout = timestamp_s <= self.breakout_duration_s
        referees_detected = 0
        snake_teams: set[Team] = set()
        snake_count = 0
        bunker_teams: set[Team] = set()
        bunker_count = 0
        new_events: list[GameEvent] = []

        for det in detections:
            if det.team == Team.REFEREE:
                referees_detected += 1
                continue

            if det.team not in (Team.TEAM_A, Team.TEAM_B):
                continue

            # 1. Out-of-bounds / Deadbox elimination check
            if det.zone in (FieldZone.OUT_OF_BOUNDS, FieldZone.DEADBOX) or det.is_eliminated:
                if self.require_prior_in_field and det.track_id not in self._seen_in_field:
                    # Ignore spectators/staff who never entered the active playing field
                    continue
                if det.track_id not in self._eliminated_ids:
                    streak = self._oob_streak.get(det.track_id, 0) + 1
                    self._oob_streak[det.track_id] = streak
                    if streak >= self.exit_confirm_frames:
                        self._eliminated_ids.add(det.track_id)
                        if det.team == Team.TEAM_A and self.team_a_alive > 0:
                            self.team_a_alive -= 1
                        elif det.team == Team.TEAM_B and self.team_b_alive > 0:
                            self.team_b_alive -= 1
                        evt = GameEvent(
                            timestamp_s=timestamp_s,
                            event_type="elimination",
                            team=det.team,
                            player_id=det.track_id,
                            zone=det.zone,
                            detail=f"{det.team.value} #{det.track_id} left field",
                        )
                        self._events.append(evt)
                        new_events.append(evt)
                continue

            # Reset OOB streak and mark player as active inside the field
            self._seen_in_field.add(det.track_id)
            self._oob_streak.pop(det.track_id, None)

            if det.track_id in self._eliminated_ids:
                continue

            # 2. Buzzer check (after breakout)
            if not is_breakout and not self.round_over:
                reached_opp_base = (
                    (det.team == Team.TEAM_A and det.zone == FieldZone.BREAKOUT_B)
                    or (det.team == Team.TEAM_B and det.zone == FieldZone.BREAKOUT_A)
                )
                if reached_opp_base:
                    bstreak = self._buzzer_streak.get(det.track_id, 0) + 1
                    self._buzzer_streak[det.track_id] = bstreak
                    if bstreak >= self.buzzer_confirm_frames:
                        self.buzzer_triggered_by = det.team
                        self.round_over = True
                        self.winner = det.team
                        evt = GameEvent(
                            timestamp_s=timestamp_s,
                            event_type="buzzer",
                            team=det.team,
                            player_id=det.track_id,
                            zone=det.zone,
                            detail=f"{det.team.value} pressed opponent buzzer!",
                        )
                        self._events.append(evt)
                        new_events.append(evt)
                else:
                    self._buzzer_streak.pop(det.track_id, None)

            # 3. Zone action intensity (Snake > Bunker)
            if det.zone == FieldZone.SNAKE:
                snake_count += 1
                snake_teams.add(det.team)
            elif det.zone == FieldZone.BUNKER_CENTER:
                bunker_count += 1
                bunker_teams.add(det.team)

        # Check elimination win condition
        if not self.round_over:
            if self.team_a_alive <= 0:
                self.round_over = True
                self.winner = Team.TEAM_B
            elif self.team_b_alive <= 0:
                self.round_over = True
                self.winner = Team.TEAM_A

        # Intensity calculation in [0, 1]
        snake_duel_bonus = 0.35 if len(snake_teams) == 2 else 0.0
        snake_intensity = min(1.0, snake_count * 0.25 + snake_duel_bonus)

        bunker_duel_bonus = 0.25 if len(bunker_teams) == 2 else 0.0
        bunker_intensity = min(1.0, bunker_count * 0.20 + bunker_duel_bonus)

        return PaintballTelemetry(
            round_elapsed_s=timestamp_s,
            team_a_alive=self.team_a_alive,
            team_b_alive=self.team_b_alive,
            referees_detected=referees_detected,
            snake_intensity=snake_intensity,
            bunker_intensity=bunker_intensity,
            buzzer_triggered_by=self.buzzer_triggered_by,
            round_over=self.round_over,
            winner=self.winner,
            is_breakout=is_breakout,
            camera_activity=dict(camera_activity or {}),
            recent_events=new_events,
        )
