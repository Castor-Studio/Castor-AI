from __future__ import annotations

from castostudio_ai_paintball.director import PaintballDirectorStateMachine
from castostudio_ai_paintball.models import (
    CameraRole,
    FieldZone,
    PlayerDetection,
    Team,
)
from castostudio_ai_paintball.rules import PaintballGameEngine


def _p(tid: int, team: Team, zone: FieldZone, has_marker: bool = True) -> PlayerDetection:
    return PlayerDetection(
        track_id=tid,
        bbox=(0.5, 0.5, 0.54, 0.65),
        confidence=0.92,
        team=team,
        zone=zone,
        has_marker_or_pack=has_marker,
        is_eliminated=(zone == FieldZone.OUT_OF_BOUNDS),
    )


def test_sdd_full_xball_5v5_round_breakout_snake_eliminations_and_buzzer():
    """
    Full 90-second Xball 5v5 scenario:
    1. 0s-5s: Breakout -> Split-screen view of both teams leaving bases.
    2. 5.5s-12s: Post-breakout -> Wide field overview.
    3. 15s-30s: Heavy Snake duel + referee nearby -> Switches to Team A / Snake side, ignores referee.
    4. 35s-55s: Two Team B players walk off field -> Score becomes 5v3.
    5. 65s: Team A runner reaches Team B base -> Buzzer pressed -> Round Over, Team A wins.
    """
    engine = PaintballGameEngine(breakout_duration_s=5.0, exit_confirm_frames=2, buzzer_confirm_frames=2)
    director = PaintballDirectorStateMachine(breakout_duration_s=5.0, min_hold_s=2.5)
    scenes = {
        CameraRole.WIDE: "scene_wide",
        CameraRole.TEAM_A: "scene_team_a",
        CameraRole.TEAM_B: "scene_team_b",
        CameraRole.SPLIT_BREAKOUT: "scene_split_breakout",
    }

    # Phase 1: Breakout (t = 1.5s)
    t1 = engine.step(
        1.5,
        [
            _p(1, Team.TEAM_A, FieldZone.BREAKOUT_A),
            _p(2, Team.TEAM_B, FieldZone.BREAKOUT_B),
            _p(90, Team.REFEREE, FieldZone.MIDFIELD, has_marker=False),
        ],
    )
    d1 = director.decide(t1, scenes)
    assert d1.role == CameraRole.SPLIT_BREAKOUT
    assert t1.team_a_alive == 5 and t1.team_b_alive == 5

    # Phase 2: Post-breakout wide overview (t = 6.0s)
    t2 = engine.step(6.0, [_p(1, Team.TEAM_A, FieldZone.MIDFIELD), _p(2, Team.TEAM_B, FieldZone.MIDFIELD)])
    d2 = director.decide(t2, scenes)
    assert d2.role == CameraRole.WIDE

    # Phase 3: Snake duel on Team A side + referee present (t = 16.0s)
    t3 = engine.step(
        16.0,
        [
            _p(1, Team.TEAM_A, FieldZone.SNAKE),
            _p(2, Team.TEAM_B, FieldZone.SNAKE),
            _p(90, Team.REFEREE, FieldZone.SNAKE, has_marker=False),
        ],
        camera_activity={CameraRole.TEAM_A: 0.92, CameraRole.TEAM_B: 0.25},
    )
    d3 = director.decide(t3, scenes)
    assert d3.role == CameraRole.TEAM_A
    assert t3.snake_intensity > 0.5
    assert t3.referees_detected == 1

    # Phase 4: Two Team B players eliminated (walk off field) at t = 35.0s..35.5s
    oob_b1 = _p(21, Team.TEAM_B, FieldZone.OUT_OF_BOUNDS)
    oob_b2 = _p(22, Team.TEAM_B, FieldZone.OUT_OF_BOUNDS)
    engine.step(35.0, [oob_b1, oob_b2])
    t4 = engine.step(35.5, [oob_b1, oob_b2])
    assert t4.team_a_alive == 5
    assert t4.team_b_alive == 3

    # Phase 5: Team A runner hits Team B buzzer at t = 65.0s..65.2s
    runner = _p(1, Team.TEAM_A, FieldZone.BREAKOUT_B)
    engine.step(65.0, [runner])
    t5 = engine.step(65.2, [runner])
    assert t5.round_over is True
    assert t5.buzzer_triggered_by == Team.TEAM_A
    assert t5.winner == Team.TEAM_A

    # Verify worker metrics export
    metrics = t5.to_worker_metrics()
    assert metrics["team_a_alive"] == 5.0
    assert metrics["team_b_alive"] == 3.0
    assert metrics["round_over"] == 1.0
