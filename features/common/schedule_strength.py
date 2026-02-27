"""Strength of schedule computation.

SOS is the average win % (or Elo) of a team's opponents.
Iterative SOS adjusts for the fact that opponent strength
also depends on their opponents' strength (convergent after ~5 iterations).
"""

from __future__ import annotations

from core.models import Game
from core.types import TeamAbbr


def compute_sos(
    team: TeamAbbr,
    games: list[Game],
    team_records: dict[TeamAbbr, tuple[int, int]],  # {team: (wins, losses)}
) -> float:
    """Simple strength of schedule: average opponent win percentage.

    Args:
        team: The team to compute SOS for.
        games: All completed games involving this team.
        team_records: Current W-L records for all teams.

    Returns:
        SOS as a float (0.0-1.0). Higher = harder schedule.
    """
    opponents = []
    for g in games:
        if not g.is_completed:
            continue
        if g.home_team == team:
            opponents.append(g.away_team)
        elif g.away_team == team:
            opponents.append(g.home_team)

    if not opponents:
        return 0.5

    total_win_pct = 0.0
    for opp in opponents:
        w, l = team_records.get(opp, (0, 0))
        total = w + l
        total_win_pct += w / total if total > 0 else 0.5

    return total_win_pct / len(opponents)


def compute_iterative_sos(
    team_records: dict[TeamAbbr, tuple[int, int]],
    schedules: dict[TeamAbbr, list[TeamAbbr]],  # {team: [opponents]}
    iterations: int = 5,
) -> dict[TeamAbbr, float]:
    """Iterative SOS that accounts for opponent's opponent quality.

    Each iteration refines SOS by using the previous iteration's
    opponent-adjusted win percentage.
    """
    teams = list(team_records.keys())

    # Initialize with raw win percentages
    strength: dict[TeamAbbr, float] = {}
    for t in teams:
        w, l = team_records.get(t, (0, 0))
        total = w + l
        strength[t] = w / total if total > 0 else 0.5

    for _ in range(iterations):
        new_strength: dict[TeamAbbr, float] = {}
        for t in teams:
            opponents = schedules.get(t, [])
            if not opponents:
                new_strength[t] = 0.5
                continue
            opp_strength = sum(strength.get(o, 0.5) for o in opponents) / len(opponents)
            w, l = team_records.get(t, (0, 0))
            total = w + l
            raw_pct = w / total if total > 0 else 0.5
            # Blend raw record with opponent quality
            new_strength[t] = 0.5 * raw_pct + 0.5 * opp_strength
        strength = new_strength

    return strength


def compute_remaining_sos(
    team: TeamAbbr,
    remaining_games: list[Game],
    team_strengths: dict[TeamAbbr, float],
) -> float:
    """Strength of remaining schedule for season-long projections."""
    opponents = []
    for g in remaining_games:
        if g.home_team == team:
            opponents.append(g.away_team)
        elif g.away_team == team:
            opponents.append(g.home_team)

    if not opponents:
        return 0.5

    return sum(team_strengths.get(o, 0.5) for o in opponents) / len(opponents)
