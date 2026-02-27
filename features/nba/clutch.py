"""NBA clutch performance features.

Clutch performance (games within 5 points in the last 5 minutes)
has some predictive value for close-game outcomes, though less
year-to-year stability than overall net rating.
"""

from __future__ import annotations

from core.models import Game
from core.types import FeatureDict, TeamAbbr


def compute_clutch_features(
    team: TeamAbbr,
    completed_games: list[Game],
) -> FeatureDict:
    """Compute clutch game performance features.

    A "clutch" game is defined as final margin <= 5 points.
    """
    close_games = [
        g for g in completed_games
        if g.is_completed
        and g.home_score is not None
        and g.away_score is not None
        and abs(g.home_score - g.away_score) <= 5
        and (g.home_team == team or g.away_team == team)
    ]

    if not close_games:
        return {
            "clutch_win_pct": 0.5,
            "clutch_games": 0.0,
            "clutch_pct_of_games": 0.0,
        }

    wins = 0
    for g in close_games:
        if g.home_team == team and g.home_score > g.away_score:
            wins += 1
        elif g.away_team == team and g.away_score > g.home_score:
            wins += 1

    total_games = sum(
        1 for g in completed_games
        if g.is_completed and (g.home_team == team or g.away_team == team)
    )

    return {
        "clutch_win_pct": wins / len(close_games) if close_games else 0.5,
        "clutch_games": float(len(close_games)),
        "clutch_pct_of_games": len(close_games) / total_games if total_games > 0 else 0.0,
    }
