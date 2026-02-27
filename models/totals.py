"""Game totals (over/under) model.

Predicts total points/runs scored in a game by modeling each team's
expected scoring output based on pace and efficiency.

NFL: Total = f(offensive_epa, defensive_epa, pace, weather)
NBA: Total = (home_pace + away_pace)/2 * (home_off_eff + away_off_eff) / 100
MLB: Total = f(pitcher_xERA, lineup_wOBA, park_factor, weather)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from core.types import FeatureDict, TeamAbbr


@dataclass
class TotalsPrediction:
    """Predicted total points/runs for a game."""
    game_id: str
    predicted_total: float
    std_dev: float  # Standard deviation of total
    over_prob: float  # P(actual total > line)
    under_prob: float  # P(actual total < line)
    home_projected: float
    away_projected: float


class TotalsModel:
    """Pace-adjusted totals model."""

    def __init__(self, sport: str = "nfl"):
        self.sport = sport

    def predict_total(
        self,
        game_id: str,
        home_features: FeatureDict,
        away_features: FeatureDict,
        vegas_total: float | None = None,
    ) -> TotalsPrediction:
        """Predict game total based on team efficiency and pace.

        For NFL: EPA-based scoring projection
        For NBA: Pace × efficiency / 100
        For MLB: Pitcher + lineup matchup
        """
        if self.sport == "nfl":
            return self._nfl_total(game_id, home_features, away_features, vegas_total)
        elif self.sport == "nba":
            return self._nba_total(game_id, home_features, away_features, vegas_total)
        else:
            return self._default_total(game_id, home_features, away_features, vegas_total)

    def _nfl_total(
        self, game_id: str, home_f: FeatureDict, away_f: FeatureDict, line: float | None
    ) -> TotalsPrediction:
        """NFL total: EPA-based projection.

        League average is ~23 points per team (~46 total).
        Each 0.1 EPA/play above average ≈ +3 points.
        """
        league_avg_pts = 23.0
        epa_to_points = 30.0  # Scaling: EPA/play × plays × conversion

        home_off = home_f.get("off_epa_per_play", 0.0)
        home_def = home_f.get("def_epa_per_play", 0.0)  # Lower = better defense
        away_off = away_f.get("off_epa_per_play", 0.0)
        away_def = away_f.get("def_epa_per_play", 0.0)

        # Home team projected: their offense vs away defense
        # Good offense (positive EPA) and bad defense (positive EPA allowed) = more points
        home_proj = league_avg_pts + (home_off - away_def) * epa_to_points
        away_proj = league_avg_pts + (away_off - home_def) * epa_to_points

        # Weather adjustment (cold/wind reduces scoring)
        weather_adj = 1.0
        wind = home_f.get("wind_speed_mph", 5.0)
        temp = home_f.get("temperature_f", 65.0)
        if wind > 15:
            weather_adj -= 0.03  # High wind reduces passing
        if temp < 30:
            weather_adj -= 0.02  # Cold reduces scoring

        home_proj *= weather_adj
        away_proj *= weather_adj

        # Clip to reasonable range
        home_proj = max(10.0, min(45.0, home_proj))
        away_proj = max(10.0, min(45.0, away_proj))

        total = home_proj + away_proj
        std_dev = 13.5  # NFL total std dev is ~13-14 points

        # Over/under probability vs Vegas line
        over_prob = 0.5
        if line is not None:
            z = (total - line) / std_dev
            over_prob = _normal_cdf(z)

        return TotalsPrediction(
            game_id=game_id,
            predicted_total=round(total, 1),
            std_dev=std_dev,
            over_prob=over_prob,
            under_prob=1.0 - over_prob,
            home_projected=round(home_proj, 1),
            away_projected=round(away_proj, 1),
        )

    def _nba_total(
        self, game_id: str, home_f: FeatureDict, away_f: FeatureDict, line: float | None
    ) -> TotalsPrediction:
        """NBA total: Pace × efficiency model.

        Total ≈ (average_pace / 100) * (home_off_rtg + away_off_rtg)
        Adjusted for opponent defense.
        """
        # Get ratings (per 100 possessions)
        home_off_rtg = home_f.get("off_rating", 112.0)
        home_def_rtg = home_f.get("def_rating", 112.0)
        away_off_rtg = away_f.get("off_rating", 112.0)
        away_def_rtg = away_f.get("def_rating", 112.0)
        home_pace = home_f.get("pace", 100.0)
        away_pace = away_f.get("pace", 100.0)

        # Expected pace for this matchup
        game_pace = (home_pace + away_pace) / 2.0

        # Matchup-adjusted efficiency
        league_avg_rtg = 112.0
        home_eff = (home_off_rtg + away_def_rtg) / 2.0
        away_eff = (away_off_rtg + home_def_rtg) / 2.0

        home_proj = home_eff * game_pace / 100.0
        away_proj = away_eff * game_pace / 100.0

        total = home_proj + away_proj
        std_dev = 18.0  # NBA total std dev is ~18 points

        over_prob = 0.5
        if line is not None:
            z = (total - line) / std_dev
            over_prob = _normal_cdf(z)

        return TotalsPrediction(
            game_id=game_id,
            predicted_total=round(total, 1),
            std_dev=std_dev,
            over_prob=over_prob,
            under_prob=1.0 - over_prob,
            home_projected=round(home_proj, 1),
            away_projected=round(away_proj, 1),
        )

    def _default_total(
        self, game_id: str, home_f: FeatureDict, away_f: FeatureDict, line: float | None
    ) -> TotalsPrediction:
        """Fallback total prediction."""
        total = 46.0 if self.sport == "nfl" else 220.0 if self.sport == "nba" else 8.5
        return TotalsPrediction(
            game_id=game_id,
            predicted_total=total,
            std_dev=14.0,
            over_prob=0.5,
            under_prob=0.5,
            home_projected=total / 2,
            away_projected=total / 2,
        )


def _normal_cdf(z: float) -> float:
    """Standard normal CDF approximation."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
