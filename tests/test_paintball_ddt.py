from __future__ import annotations

import numpy as np
import pytest

from castostudio_ai_paintball.classifier import classify_torso_hsv
from castostudio_ai_paintball.models import FieldZone, PlayerDetection, Team
from castostudio_ai_paintball.rules import PaintballGameEngine


def _patch(h: int, s: int, v: int) -> np.ndarray:
    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    arr[:, :] = (h, s, v)
    return arr


@pytest.mark.parametrize(
    ("color_name", "hsv", "has_marker", "expected"),
    [
        ("yellow_no_marker", (28, 220, 220), False, Team.REFEREE),
        ("black_no_marker", (0, 15, 25), False, Team.REFEREE),
        ("white_no_marker", (0, 10, 240), False, Team.REFEREE),
        ("red_with_marker", (2, 220, 210), True, Team.TEAM_A),
        ("blue_with_marker", (110, 220, 210), True, Team.TEAM_B),
    ],
)
def test_ddt_referee_and_team_classification_matrix(
    color_name: str,
    hsv: tuple[int, int, int],
    has_marker: bool,
    expected: Team,
):
    roi = _patch(*hsv)
    result = classify_torso_hsv(
        roi,
        has_marker_or_pack=has_marker,
        team_a_hue=2.0,
        team_b_hue=110.0,
    )
    assert result == expected, f"Failed for {color_name}"


@pytest.mark.parametrize(
    ("eliminations_a", "eliminations_b", "expected_a", "expected_b", "expected_over", "expected_winner"),
    [
        (0, 0, 5, 5, False, None),
        (0, 1, 5, 4, False, None),
        (1, 1, 4, 4, False, None),
        (2, 4, 3, 1, False, None),
        (4, 4, 1, 1, False, None),
        (5, 4, 0, 1, True, Team.TEAM_B),
        (3, 5, 2, 0, True, Team.TEAM_A),
    ],
)
def test_ddt_xball_5v5_elimination_matrix(
    eliminations_a: int,
    eliminations_b: int,
    expected_a: int,
    expected_b: int,
    expected_over: bool,
    expected_winner: Team | None,
):
    engine = PaintballGameEngine(exit_confirm_frames=1)
    detections: list[PlayerDetection] = []
    for idx in range(eliminations_a):
        detections.append(
            PlayerDetection(
                track_id=100 + idx,
                bbox=(0.4, 0.02, 0.45, 0.08),
                confidence=0.9,
                team=Team.TEAM_A,
                zone=FieldZone.OUT_OF_BOUNDS,
                has_marker_or_pack=True,
                is_eliminated=True,
            )
        )
    for idx in range(eliminations_b):
        detections.append(
            PlayerDetection(
                track_id=200 + idx,
                bbox=(0.6, 0.02, 0.65, 0.08),
                confidence=0.9,
                team=Team.TEAM_B,
                zone=FieldZone.OUT_OF_BOUNDS,
                has_marker_or_pack=True,
                is_eliminated=True,
            )
        )

    telemetry = engine.step(timestamp_s=12.0, detections=detections)
    assert telemetry.team_a_alive == expected_a
    assert telemetry.team_b_alive == expected_b
    assert telemetry.round_over is expected_over
    assert telemetry.winner == expected_winner
