"""Motivation and playoff context features.

Teams in playoff clinch/elimination scenarios may perform differently:
- Teams fighting for playoff spots in final weeks play harder
- Teams that have clinched may rest starters
- Divisional games late in the season carry extra weight
"""

from __future__ import annotations

from core.types import FeatureDict, TeamAbbr


def compute_motivation_features(
    team: TeamAbbr,
    wins: int,
    losses: int,
    games_remaining: int,
    playoff_threshold_wins: int,
    has_clinched: bool = False,
    is_eliminated: bool = False,
) -> FeatureDict:
    """Compute motivation-related features for a team.

    Args:
        team: Team abbreviation.
        wins/losses: Current record.
        games_remaining: Games left in regular season.
        playoff_threshold_wins: Approximate wins needed for playoffs.
        has_clinched: Whether team has clinched a playoff spot.
        is_eliminated: Whether team is eliminated from playoffs.
    """
    max_possible_wins = wins + games_remaining
    win_pct = wins / (wins + losses) if (wins + losses) > 0 else 0.5

    # Can they still make playoffs?
    can_make_playoffs = max_possible_wins >= playoff_threshold_wins and not is_eliminated

    # Are they in a "must-win" zone?
    wins_needed = max(0, playoff_threshold_wins - wins)
    if games_remaining > 0 and can_make_playoffs:
        must_win_urgency = wins_needed / games_remaining
    else:
        must_win_urgency = 0.0

    return {
        "win_pct": win_pct,
        "games_remaining": float(games_remaining),
        "has_clinched": 1.0 if has_clinched else 0.0,
        "is_eliminated": 1.0 if is_eliminated else 0.0,
        "can_make_playoffs": 1.0 if can_make_playoffs else 0.0,
        "must_win_urgency": min(1.0, must_win_urgency),
        "clinched_resting_risk": 1.0 if has_clinched and games_remaining <= 2 else 0.0,
    }
