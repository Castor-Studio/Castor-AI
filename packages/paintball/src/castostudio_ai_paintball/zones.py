from __future__ import annotations

from dataclasses import dataclass

from .models import FieldZone


@dataclass(frozen=True, slots=True)
class FieldConfig:
    """Normalized [0..1] field zone boundaries for the wide tactical camera."""

    oob_top_y: float = 0.16
    oob_bottom_y: float = 0.92
    breakout_a_max_x: float = 0.14
    breakout_b_min_x: float = 0.86
    snake_min_y: float = 0.68
    snake_min_x: float = 0.05
    snake_max_x: float = 0.95
    bunker_min_x: float = 0.35
    bunker_max_x: float = 0.65
    bunker_min_y: float = 0.30
    bunker_max_y: float = 0.68
    doritos_max_y: float = 0.30


def classify_zone(
    bbox: tuple[float, float, float, float],
    config: FieldConfig | None = None,
) -> FieldZone:
    """Classify a normalized bounding box (x1, y1, x2, y2) into a Speedball field zone."""
    cfg = config or FieldConfig()
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    if cy < cfg.oob_top_y or cy > cfg.oob_bottom_y:
        return FieldZone.OUT_OF_BOUNDS

    if cfg.snake_min_y <= cy <= cfg.oob_bottom_y and cfg.snake_min_x <= cx <= cfg.snake_max_x:
        return FieldZone.SNAKE

    # Breakout / Buzzer boxes sit centered along the left/right baselines (not in the Snake/Doritos corners)
    if 0.25 <= cy < cfg.snake_min_y:
        if cx <= cfg.breakout_a_max_x:
            return FieldZone.BREAKOUT_A
        if cx >= cfg.breakout_b_min_x:
            return FieldZone.BREAKOUT_B

    if cfg.bunker_min_x <= cx <= cfg.bunker_max_x and cfg.bunker_min_y <= cy <= cfg.bunker_max_y:
        return FieldZone.BUNKER_CENTER

    if cy < cfg.doritos_max_y:
        return FieldZone.DORITOS

    return FieldZone.MIDFIELD
