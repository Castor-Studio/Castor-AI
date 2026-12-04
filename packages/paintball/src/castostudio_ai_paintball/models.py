from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Team(str, Enum):
    TEAM_A = "team_a"
    TEAM_B = "team_b"
    REFEREE = "referee"
    UNKNOWN = "unknown"


class FieldZone(str, Enum):
    BREAKOUT_A = "breakout_a"
    BREAKOUT_B = "breakout_b"
    SNAKE = "snake"
    BUNKER_CENTER = "bunker_center"
    DORITOS = "doritos"
    DEADBOX = "deadbox"
    OUT_OF_BOUNDS = "out_of_bounds"
    MIDFIELD = "midfield"


class CameraRole(str, Enum):
    WIDE = "wide"
    TEAM_A = "team_a"
    TEAM_B = "team_b"
    SPLIT_BREAKOUT = "split_breakout"


@dataclass(frozen=True, slots=True)
class PlayerDetection:
    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    team: Team
    zone: FieldZone
    has_marker_or_pack: bool = True
    is_eliminated: bool = False
    speed: float = 0.0


@dataclass(frozen=True, slots=True)
class GameEvent:
    timestamp_s: float
    event_type: str
    team: Team | None = None
    player_id: int | None = None
    zone: FieldZone | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class DirectorDecision:
    role: CameraRole
    scene_id: str
    confidence: float
    reason: str
    camera_scores: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class PaintballTelemetry:
    round_elapsed_s: float
    team_a_alive: int
    team_b_alive: int
    referees_detected: int
    snake_intensity: float
    bunker_intensity: float
    buzzer_triggered_by: Team | None = None
    round_over: bool = False
    winner: Team | None = None
    is_breakout: bool = False
    camera_activity: dict[CameraRole, float] = field(default_factory=dict)
    recent_events: list[GameEvent] = field(default_factory=list)

    def to_worker_metrics(self) -> dict[str, float]:
        """Export session metrics compatible with Castor.AI.Contracts WorkerStats."""
        return {
            "round_elapsed_s": float(self.round_elapsed_s),
            "team_a_alive": float(self.team_a_alive),
            "team_b_alive": float(self.team_b_alive),
            "referees_detected": float(self.referees_detected),
            "snake_intensity": float(self.snake_intensity),
            "bunker_intensity": float(self.bunker_intensity),
            "is_breakout": 1.0 if self.is_breakout else 0.0,
            "round_over": 1.0 if self.round_over else 0.0,
        }
