"""Line movement tracking: detect sharp money and market lag.

Vegas lines are moved by sophisticated bettors ("sharps"). When a line
moves significantly, it contains information about the true probability.
Prediction markets often lag behind these moves, creating edges.

Key signals:
- Reverse line movement: public on one side but line moves the other way → sharps
- Steam moves: rapid line changes across multiple books simultaneously
- Line timing: late moves (12h before game) are sharper than early moves
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import structlog

from core.models import VegasLine

logger = structlog.get_logger()


@dataclass
class LineMovement:
    """A detected line movement between two snapshots."""
    game_id: str
    source: str
    metric: str  # "spread", "total", "moneyline"
    old_value: float
    new_value: float
    change: float
    old_captured_at: datetime
    new_captured_at: datetime
    hours_before_game: float | None = None

    @property
    def direction(self) -> str:
        if self.change > 0:
            return "up"
        elif self.change < 0:
            return "down"
        return "none"

    @property
    def magnitude(self) -> str:
        abs_change = abs(self.change)
        if self.metric == "spread":
            if abs_change >= 2.0:
                return "major"
            elif abs_change >= 1.0:
                return "significant"
            return "minor"
        elif self.metric == "total":
            if abs_change >= 3.0:
                return "major"
            elif abs_change >= 1.5:
                return "significant"
            return "minor"
        return "minor"


class LineMovementTracker:
    """Track and analyze line movements over time."""

    def __init__(self):
        self._history: dict[str, list[VegasLine]] = {}  # {game_id: [snapshots]}

    def add_snapshot(self, line: VegasLine) -> None:
        """Record a new line snapshot."""
        self._history.setdefault(line.game_id, []).append(line)

    def detect_movements(
        self, game_id: str, min_spread_change: float = 0.5, min_total_change: float = 1.0
    ) -> list[LineMovement]:
        """Detect significant line movements for a game."""
        snapshots = self._history.get(game_id, [])
        if len(snapshots) < 2:
            return []

        # Sort chronologically
        sorted_snaps = sorted(snapshots, key=lambda s: s.captured_at)
        movements: list[LineMovement] = []

        for i in range(1, len(sorted_snaps)):
            prev = sorted_snaps[i - 1]
            curr = sorted_snaps[i]

            # Spread movement
            if prev.spread is not None and curr.spread is not None:
                change = curr.spread - prev.spread
                if abs(change) >= min_spread_change:
                    movements.append(LineMovement(
                        game_id=game_id,
                        source=curr.source,
                        metric="spread",
                        old_value=prev.spread,
                        new_value=curr.spread,
                        change=change,
                        old_captured_at=prev.captured_at,
                        new_captured_at=curr.captured_at,
                    ))

            # Total movement
            if prev.total is not None and curr.total is not None:
                change = curr.total - prev.total
                if abs(change) >= min_total_change:
                    movements.append(LineMovement(
                        game_id=game_id,
                        source=curr.source,
                        metric="total",
                        old_value=prev.total,
                        new_value=curr.total,
                        change=change,
                        old_captured_at=prev.captured_at,
                        new_captured_at=curr.captured_at,
                    ))

        return movements

    def get_opening_vs_current(self, game_id: str) -> dict[str, float] | None:
        """Compare opening line to current line for a game."""
        snapshots = self._history.get(game_id, [])
        if len(snapshots) < 2:
            return None

        sorted_snaps = sorted(snapshots, key=lambda s: s.captured_at)
        opening = sorted_snaps[0]
        current = sorted_snaps[-1]

        result: dict[str, float] = {}
        if opening.spread is not None and current.spread is not None:
            result["spread_movement"] = current.spread - opening.spread
        if opening.total is not None and current.total is not None:
            result["total_movement"] = current.total - opening.total

        return result if result else None
