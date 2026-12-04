from __future__ import annotations

import numpy as np

from .models import Team


def _circular_hue_distance(h1: float, h2: float) -> float:
    """Circular distance on OpenCV Hue scale [0, 179]."""
    diff = abs(h1 - h2) % 180.0
    return min(diff, 180.0 - diff)


def is_referee_uniform_hsv(hsv_roi: np.ndarray) -> bool:
    """
    Detect Black, Yellow, or White referee uniforms in an HSV ROI.

    OpenCV HSV ranges: H in [0, 179], S in [0, 255], V in [0, 255].
    """
    if hsv_roi.size == 0:
        return False

    h_med = float(np.median(hsv_roi[:, :, 0]))
    s_med = float(np.median(hsv_roi[:, :, 1]))
    v_med = float(np.median(hsv_roi[:, :, 2]))

    is_black = v_med < 55.0
    is_white = s_med < 45.0 and v_med > 180.0
    is_yellow = 18.0 <= h_med <= 38.0 and s_med >= 80.0 and v_med >= 100.0

    return is_black or is_white or is_yellow


def classify_torso_hsv(
    hsv_roi: np.ndarray,
    has_marker_or_pack: bool = True,
    team_a_hue: float | None = 2.0,
    team_b_hue: float | None = 110.0,
) -> Team:
    """
    Classify a detected person as Team A, Team B, or Referee.

    Referees wear Black, Yellow, or White and never carry a marker or pod pack.
    """
    if hsv_roi.size == 0:
        return Team.UNKNOWN

    if not has_marker_or_pack:
        if is_referee_uniform_hsv(hsv_roi):
            return Team.REFEREE
        # Even if lighting shifts the uniform hue, no marker/pack is a strong referee signal
        return Team.REFEREE

    # Players with marker/pack: classify by jersey hue
    s_med = float(np.median(hsv_roi[:, :, 1]))
    v_med = float(np.median(hsv_roi[:, :, 2]))
    if s_med < 30.0 or v_med < 35.0:
        # Very desaturated/dark jersey with marker -> cannot distinguish hue reliably
        return Team.UNKNOWN

    h_med = float(np.median(hsv_roi[:, :, 0]))
    if team_a_hue is None or team_b_hue is None:
        # Default fallback split: warm hues (< 45 or > 150) vs cool hues
        if h_med < 45.0 or h_med > 150.0:
            return Team.TEAM_A
        return Team.TEAM_B

    dist_a = _circular_hue_distance(h_med, team_a_hue)
    dist_b = _circular_hue_distance(h_med, team_b_hue)
    return Team.TEAM_A if dist_a <= dist_b else Team.TEAM_B
