"""MLB park factor data.

Park factors measure how much a ballpark inflates or deflates offense:
- Coors Field (COL): ~1.30 (30% more runs than average)
- Oracle Park (SF): ~0.85 (15% fewer runs)
- League average: 1.00

These are critical for:
1. Adjusting batter/pitcher stats to neutral-park equivalents
2. Predicting game totals (over/under)
3. Evaluating platoon matchups (some parks favor lefties/righties)
"""

from __future__ import annotations

# Historical park factors (runs, multi-year average)
# Source: ESPN Park Factors (5-year average)
PARK_FACTORS: dict[str, float] = {
    "COL": 1.30,  # Coors Field (altitude effect)
    "CIN": 1.10,  # Great American Ball Park
    "TEX": 1.08,  # Globe Life Field
    "BOS": 1.06,  # Fenway Park (Green Monster)
    "PHI": 1.05,  # Citizens Bank Park
    "CHC": 1.04,  # Wrigley Field
    "MIL": 1.03,  # American Family Field
    "BAL": 1.02,  # Camden Yards
    "TOR": 1.02,  # Rogers Centre
    "ARI": 1.01,  # Chase Field
    "MIN": 1.01,  # Target Field
    "LAA": 1.00,  # Angel Stadium
    "CWS": 1.00,  # Guaranteed Rate Field
    "ATL": 1.00,  # Truist Park
    "HOU": 0.99,  # Minute Maid Park
    "NYY": 0.99,  # Yankee Stadium
    "DET": 0.98,  # Comerica Park
    "WAS": 0.98,  # Nationals Park
    "CLE": 0.97,  # Progressive Field
    "KC": 0.97,   # Kauffman Stadium
    "STL": 0.97,  # Busch Stadium
    "PIT": 0.96,  # PNC Park
    "LAD": 0.96,  # Dodger Stadium
    "SD": 0.95,   # Petco Park
    "TB": 0.95,   # Tropicana Field
    "NYM": 0.94,  # Citi Field
    "SEA": 0.94,  # T-Mobile Park
    "SF": 0.93,   # Oracle Park
    "OAK": 0.93,  # Oakland Coliseum
    "MIA": 0.92,  # LoanDepot Park
}

# Default for unknown parks
DEFAULT_PARK_FACTOR = 1.00


def get_park_factor(team: str) -> float:
    """Get park factor for a team's home ballpark."""
    return PARK_FACTORS.get(team, DEFAULT_PARK_FACTOR)


def adjust_for_park(stat_value: float, park_factor: float) -> float:
    """Adjust a rate stat to league-average park.

    e.g., a player with 0.350 wOBA at Coors (PF=1.30):
    adjusted = 0.350 / 1.30 ≈ 0.269 (much less impressive in neutral park)
    """
    if park_factor <= 0:
        return stat_value
    return stat_value / park_factor
