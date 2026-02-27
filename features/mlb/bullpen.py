"""MLB bullpen fatigue features.

Bullpen usage and fatigue are major factors in MLB game outcomes:
- Relievers who pitched the previous day are ~15% less effective
- Pitching 3 days in a row leads to significant performance drops
- High-leverage innings the day before compound fatigue more than mop-up work
"""

from __future__ import annotations

from datetime import datetime, timedelta

from core.types import FeatureDict, TeamAbbr


def compute_bullpen_fatigue(
    team: TeamAbbr,
    game_date: datetime,
    recent_pitcher_usage: list[dict],  # [{pitcher_name, date, innings_pitched, pitches}]
) -> FeatureDict:
    """Compute bullpen fatigue features.

    Args:
        team: Team abbreviation.
        game_date: Date of the upcoming game.
        recent_pitcher_usage: Pitcher usage from last 5 days.

    Each entry: {
        "pitcher": str, "date": datetime, "innings": float, "pitches": int,
        "is_closer": bool, "is_setup": bool
    }
    """
    if not recent_pitcher_usage:
        return {
            "bullpen_innings_last_3_days": 0.0,
            "bullpen_pitches_last_3_days": 0.0,
            "relievers_on_consecutive_days": 0.0,
            "closer_available": 1.0,
            "high_leverage_fatigue": 0.0,
        }

    three_days_ago = game_date - timedelta(days=3)
    one_day_ago = game_date - timedelta(days=1)

    # Recent usage
    recent_3d = [u for u in recent_pitcher_usage if u["date"] >= three_days_ago]
    innings_3d = sum(u.get("innings", 0) for u in recent_3d)
    pitches_3d = sum(u.get("pitches", 0) for u in recent_3d)

    # Count relievers who pitched consecutive days
    by_pitcher: dict[str, list[datetime]] = {}
    for u in recent_pitcher_usage:
        by_pitcher.setdefault(u["pitcher"], []).append(u["date"])

    consecutive = 0
    for pitcher, dates in by_pitcher.items():
        sorted_dates = sorted(dates)
        for i in range(len(sorted_dates) - 1):
            if (sorted_dates[i + 1] - sorted_dates[i]).days <= 1:
                consecutive += 1
                break

    # Closer availability
    closer_pitched_yesterday = any(
        u.get("is_closer", False) and u["date"] >= one_day_ago
        for u in recent_pitcher_usage
    )
    closer_pitched_consecutive = False
    for pitcher, dates in by_pitcher.items():
        if any(u["pitcher"] == pitcher and u.get("is_closer") for u in recent_pitcher_usage):
            if len(dates) >= 2:
                sorted_d = sorted(dates)
                if (sorted_d[-1] - sorted_d[-2]).days <= 1:
                    closer_pitched_consecutive = True

    # High-leverage fatigue (setup + closer usage)
    hl_usage = [u for u in recent_3d if u.get("is_closer") or u.get("is_setup")]
    hl_innings = sum(u.get("innings", 0) for u in hl_usage)

    return {
        "bullpen_innings_last_3_days": innings_3d,
        "bullpen_pitches_last_3_days": float(pitches_3d),
        "relievers_on_consecutive_days": float(consecutive),
        "closer_available": 0.0 if closer_pitched_consecutive else 1.0,
        "high_leverage_fatigue": hl_innings,
    }
