from __future__ import annotations

import numpy as np
import pytest

from castostudio_ai_paintball.classifier import classify_torso_hsv
from castostudio_ai_paintball.director import PaintballDirectorStateMachine
from castostudio_ai_paintball.models import (
    CameraRole,
    FieldZone,
    PlayerDetection,
    Team,
)
from castostudio_ai_paintball.rules import PaintballGameEngine
from castostudio_ai_paintball.zones import FieldConfig, classify_zone


def _solid_hsv_patch(h: int, s: int, v: int, size: int = 20) -> np.ndarray:
    patch = np.zeros((size, size, 3), dtype=np.uint8)
    patch[:, :] = (h, s, v)
    return patch


# ---------------------------------------------------------------------------
# 1. Classifier TDD Tests (Team vs Referee: Black / Yellow / White, no marker)
# ---------------------------------------------------------------------------


def test_classifier_identifies_yellow_referee_without_marker():
    yellow_hsv = _solid_hsv_patch(h=28, s=220, v=220)
    assert classify_torso_hsv(yellow_hsv, has_marker_or_pack=False) == Team.REFEREE


def test_classifier_identifies_black_referee_without_marker():
    black_hsv = _solid_hsv_patch(h=0, s=20, v=25)
    assert classify_torso_hsv(black_hsv, has_marker_or_pack=False) == Team.REFEREE


def test_classifier_identifies_white_referee_without_marker():
    white_hsv = _solid_hsv_patch(h=0, s=15, v=235)
    assert classify_torso_hsv(white_hsv, has_marker_or_pack=False) == Team.REFEREE


def test_classifier_separates_red_and_blue_players_with_markers():
    red_hsv = _solid_hsv_patch(h=2, s=210, v=200)
    blue_hsv = _solid_hsv_patch(h=112, s=210, v=200)
    assert (
        classify_torso_hsv(red_hsv, has_marker_or_pack=True, team_a_hue=2.0, team_b_hue=112.0)
        == Team.TEAM_A
    )
    assert (
        classify_torso_hsv(blue_hsv, has_marker_or_pack=True, team_a_hue=2.0, team_b_hue=112.0)
        == Team.TEAM_B
    )


# ---------------------------------------------------------------------------
# 2. Field Zones TDD Tests (Snake, Bunker, Breakout/Buzzer, Out-of-Bounds)
# ---------------------------------------------------------------------------


def test_classify_zone_identifies_snake_bunker_bases_and_oob():
    cfg = FieldConfig()
    assert classify_zone((0.40, 0.70, 0.45, 0.85), cfg) == FieldZone.SNAKE
    assert classify_zone((0.46, 0.40, 0.52, 0.58), cfg) == FieldZone.BUNKER_CENTER
    assert classify_zone((0.02, 0.40, 0.08, 0.60), cfg) == FieldZone.BREAKOUT_A
    assert classify_zone((0.90, 0.40, 0.96, 0.60), cfg) == FieldZone.BREAKOUT_B
    assert classify_zone((0.40, 0.01, 0.45, 0.08), cfg) == FieldZone.OUT_OF_BOUNDS


# ---------------------------------------------------------------------------
# 3. Xball 5v5 Game Engine TDD Tests
# ---------------------------------------------------------------------------


def _player(
    track_id: int,
    team: Team,
    zone: FieldZone,
    has_marker: bool = True,
) -> PlayerDetection:
    return PlayerDetection(
        track_id=track_id,
        bbox=(0.45, 0.45, 0.50, 0.60),
        confidence=0.9,
        team=team,
        zone=zone,
        has_marker_or_pack=has_marker,
        is_eliminated=(zone == FieldZone.OUT_OF_BOUNDS),
    )


def test_game_engine_starts_at_5v5():
    engine = PaintballGameEngine(exit_confirm_frames=2)
    telemetry = engine.step(timestamp_s=0.5, detections=[])
    assert telemetry.team_a_alive == 5
    assert telemetry.team_b_alive == 5
    assert telemetry.round_over is False


def test_game_engine_decrements_only_once_when_player_leaves_field():
    engine = PaintballGameEngine(exit_confirm_frames=2)
    oob_player = _player(track_id=7, team=Team.TEAM_A, zone=FieldZone.OUT_OF_BOUNDS)

    t1 = engine.step(timestamp_s=10.0, detections=[oob_player])
    assert t1.team_a_alive == 5  # Not yet confirmed

    t2 = engine.step(timestamp_s=10.2, detections=[oob_player])
    assert t2.team_a_alive == 4  # Confirmed exit

    # Subsequent frames with same eliminated track_id must not double-count
    t3 = engine.step(timestamp_s=10.4, detections=[oob_player])
    assert t3.team_a_alive == 4


def test_game_engine_ignores_referees_for_roster_and_buzzer():
    engine = PaintballGameEngine(exit_confirm_frames=1)
    ref_in_base = _player(
        track_id=99,
        team=Team.REFEREE,
        zone=FieldZone.BREAKOUT_B,
        has_marker=False,
    )
    ref_oob = _player(
        track_id=100,
        team=Team.REFEREE,
        zone=FieldZone.OUT_OF_BOUNDS,
        has_marker=False,
    )
    telemetry = engine.step(timestamp_s=15.0, detections=[ref_in_base, ref_oob])
    assert telemetry.team_a_alive == 5
    assert telemetry.team_b_alive == 5
    assert telemetry.referees_detected == 2
    assert telemetry.buzzer_triggered_by is None
    assert telemetry.round_over is False


def test_game_engine_triggers_buzzer_when_player_reaches_opponent_base():
    engine = PaintballGameEngine(breakout_duration_s=5.0, buzzer_confirm_frames=2)
    runner = _player(track_id=3, team=Team.TEAM_A, zone=FieldZone.BREAKOUT_B)

    engine.step(timestamp_s=25.0, detections=[runner])
    telemetry = engine.step(timestamp_s=25.2, detections=[runner])

    assert telemetry.buzzer_triggered_by == Team.TEAM_A
    assert telemetry.round_over is True
    assert telemetry.winner == Team.TEAM_A


# ---------------------------------------------------------------------------
# 4. Director State Machine TDD Tests (Breakout Split -> Wide -> Snake/Bunker)
# ---------------------------------------------------------------------------


def test_director_uses_split_view_during_breakout_then_switches_to_wide():
    director = PaintballDirectorStateMachine(breakout_duration_s=5.0, min_hold_s=2.0)
    engine = PaintballGameEngine(breakout_duration_s=5.0)
    scenes = {
        CameraRole.WIDE: "cam_wide",
        CameraRole.TEAM_A: "cam_team_a",
        CameraRole.TEAM_B: "cam_team_b",
        CameraRole.SPLIT_BREAKOUT: "cam_split_breakout",
    }

    t_breakout = engine.step(timestamp_s=1.0, detections=[])
    dec_breakout = director.decide(t_breakout, scenes)
    assert dec_breakout.role == CameraRole.SPLIT_BREAKOUT
    assert dec_breakout.scene_id == "cam_split_breakout"

    t_post = engine.step(timestamp_s=5.5, detections=[])
    dec_post = director.decide(t_post, scenes)
    assert dec_post.role == CameraRole.WIDE
    assert dec_post.scene_id == "cam_wide"


def test_director_prioritizes_snake_over_bunker_and_respects_min_hold():
    director = PaintballDirectorStateMachine(breakout_duration_s=5.0, min_hold_s=2.5)
    engine = PaintballGameEngine(breakout_duration_s=5.0)
    scenes = {
        CameraRole.WIDE: "cam_wide",
        CameraRole.TEAM_A: "cam_team_a",
        CameraRole.TEAM_B: "cam_team_b",
    }

    # Post-breakout baseline on WIDE
    t0 = engine.step(timestamp_s=6.0, detections=[])
    assert director.decide(t0, scenes).role == CameraRole.WIDE

    # Snake duel on Team A side at 9.0s (past min_hold)
    snake_a = _player(1, Team.TEAM_A, FieldZone.SNAKE)
    snake_b = _player(2, Team.TEAM_B, FieldZone.SNAKE)
    t1 = engine.step(
        timestamp_s=9.0,
        detections=[snake_a, snake_b],
        camera_activity={CameraRole.TEAM_A: 0.9, CameraRole.TEAM_B: 0.2},
    )
    dec1 = director.decide(t1, scenes)
    assert dec1.role == CameraRole.TEAM_A

    # Immediate spike on TEAM_B at 9.5s must be held back by min_hold_s=2.5s
    t2 = engine.step(
        timestamp_s=9.5,
        detections=[snake_a, snake_b],
        camera_activity={CameraRole.TEAM_A: 0.1, CameraRole.TEAM_B: 0.95},
    )
    dec2 = director.decide(t2, scenes)
    assert dec2.role == CameraRole.TEAM_A


def test_paintball_module_is_registered_and_hud_renders():
    from castostudio_ai_core.registry import ModuleRegistry
    from castostudio_ai_paintball import PaintballModule
    from castostudio_ai_paintball.hud import compose_split_breakout, render_paintball_hud

    registry = ModuleRegistry()
    assert "paintball" in registry.available_modules()
    assert isinstance(registry.create("paintball"), PaintballModule)

    frame_a = np.zeros((360, 640, 3), dtype=np.uint8)
    frame_b = np.zeros((360, 640, 3), dtype=np.uint8)
    split = compose_split_breakout(frame_a, frame_b, target_size=(1280, 720))
    assert split.shape == (720, 1280, 3)

    engine = PaintballGameEngine()
    director = PaintballDirectorStateMachine()
    telemetry = engine.step(1.0, [])
    decision = director.decide(telemetry, {CameraRole.WIDE: "w", CameraRole.SPLIT_BREAKOUT: "s"})
    hud = render_paintball_hud(split, telemetry, decision, inference_ms=12.3, fps=30.0)
    assert hud.shape == (720, 1280, 3)


def test_game_engine_ignores_spectators_never_seen_in_field():
    engine = PaintballGameEngine(exit_confirm_frames=1, require_prior_in_field=True)
    spectator = _player(track_id=55, team=Team.TEAM_B, zone=FieldZone.OUT_OF_BOUNDS)
    t1 = engine.step(timestamp_s=2.0, detections=[spectator])
    assert t1.team_b_alive == 5  # Spectator behind net ignored

    active_player = _player(track_id=56, team=Team.TEAM_B, zone=FieldZone.MIDFIELD)
    engine.step(timestamp_s=3.0, detections=[active_player])
    exiting_player = _player(track_id=56, team=Team.TEAM_B, zone=FieldZone.OUT_OF_BOUNDS)
    t2 = engine.step(timestamp_s=4.0, detections=[exiting_player])
    assert t2.team_b_alive == 4  # Real player leaving field decrements once


# ---------------------------------------------------------------------------
# 5. Fixed-Camera Club Detector TDD Tests (Median BG + Spawn-Side + Referees)
# ---------------------------------------------------------------------------


def test_fixed_camera_detector_ignores_static_bunkers_and_detects_prone_players():
    from castostudio_ai_paintball.fixed_detector import FixedCameraDetector

    # Static background with grass (green) and a big red inflatable bunker in the center
    bg = np.full((360, 640, 3), (40, 120, 40), dtype=np.uint8)
    bg[120:220, 280:360] = (30, 30, 210)  # Static red bunker

    detector = FixedCameraDetector(bleachers_max_y=0.10, diff_threshold=30)
    detector.calibrate_background([bg.copy(), bg.copy(), bg.copy()])

    # Frame 1: no players -> 0 detections (static red bunker must NOT be detected)
    assert detector.detect_frame(bg.copy()) == []

    # Frame 2: prone/crawling dark player on left (x=100..155, y=180..205) + spectator in bleachers (y=5..25)
    f2 = bg.copy()
    f2[180:205, 100:155] = (20, 20, 25)  # Prone player in dark jersey
    f2[5:25, 300:320] = (230, 230, 230)  # Spectator in top bleachers (must be ignored)
    dets = detector.detect_frame(f2)
    assert len(dets) == 1
    assert dets[0].team == Team.TEAM_A


def test_fixed_camera_detector_identifies_striped_referee_and_preserves_team_across_midfield():
    from castostudio_ai_paintball.fixed_detector import FixedCameraDetector

    bg = np.full((360, 640, 3), (40, 120, 40), dtype=np.uint8)
    detector = FixedCameraDetector(bleachers_max_y=0.08, diff_threshold=30)
    detector.calibrate_background([bg.copy(), bg.copy(), bg.copy()])

    # Frame 1: standing yellow/black striped referee on left + Team A player on left
    f1 = bg.copy()
    # Yellow/black vertical stripes (BGR yellow = (0, 230, 240))
    f1[100:180, 60:86] = (15, 15, 15)
    f1[100:180, 64:70] = (0, 230, 240)
    f1[100:180, 76:82] = (0, 230, 240)
    # Dark Team A player near midfield left (x=280..310)
    f1[160:200, 280:310] = (25, 25, 30)

    dets1 = detector.detect_frame(f1)
    teams1 = {d.team for d in dets1}
    assert Team.REFEREE in teams1
    assert Team.TEAM_A in teams1

    # Frame 2: Team A player crosses midfield to right side (x=325..355) -> must STAY Team A
    f2 = bg.copy()
    f2[160:200, 325:355] = (25, 25, 30)
    dets2 = detector.detect_frame(f2)
    assert len(dets2) == 1
    assert dets2[0].team == Team.TEAM_A
