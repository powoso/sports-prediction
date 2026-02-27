"""Cross-sport home/away and divisional rivalry features.

Home-field advantage varies significantly by sport:
- NFL: ~2.5 points (declining from ~3 pre-2020)
- NBA: ~3-4 points (altitude-dependent; Denver home advantage is ~6)
- MLB: ~0.5 runs (smallest of the three)

Divisional games tend to be closer because teams are more familiar
with each other's tendencies.
"""

from __future__ import annotations

from core.models import Game
from core.types import FeatureDict


# Historical home-field advantage in points (updated periodically)
HOME_ADVANTAGE = {
    "nfl": 2.5,
    "nba": 3.5,
    "mlb": 0.5,
}


def compute_home_away_features(game: Game, division_map: dict[str, str] | None = None) -> FeatureDict:
    """Compute home/away and rivalry features.

    Args:
        game: The game to compute features for.
        division_map: Optional mapping of team abbreviation to division string.
    """
    sport = game.sport.value if hasattr(game.sport, "value") else str(game.sport)

    features: FeatureDict = {
        "is_home": 1.0,  # From home team's perspective
        "home_field_advantage_pts": HOME_ADVANTAGE.get(sport, 2.5),
    }

    # Divisional matchup
    if division_map:
        home_div = division_map.get(game.home_team, "")
        away_div = division_map.get(game.away_team, "")
        features["is_divisional"] = 1.0 if (home_div and home_div == away_div) else 0.0
        features["is_conference"] = 1.0 if (
            home_div[:3] == away_div[:3] if len(home_div) >= 3 and len(away_div) >= 3 else False
        ) else 0.0
    else:
        features["is_divisional"] = 0.0
        features["is_conference"] = 0.0

    return features
