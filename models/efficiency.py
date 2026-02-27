"""Regularized adjusted efficiency model.

Converts EPA-based efficiency metrics into win probabilities using a
logistic regression approach. The idea: teams with higher net EPA/play
win more often, and we can model this relationship to produce calibrated
game-by-game win probabilities.

This is the "analytical" complement to Elo (which is "empirical").
Elo learns from game outcomes; efficiency learns from play-level performance.
They correlate but capture different signals — Elo includes "clutch" and
close-game performance while efficiency captures underlying quality.
"""

from __future__ import annotations

import math

import numpy as np

from core.enums import Sport
from core.models import Game, Prediction
from core.types import FeatureDict, TeamAbbr
from models.base import BaseSportModel


class EfficiencyModel(BaseSportModel):
    """Win probability model based on team efficiency metrics."""

    name = "efficiency"

    def __init__(self, sport: str = "nfl"):
        self.sport = sport
        self._team_features: dict[TeamAbbr, FeatureDict] = {}

    def set_team_features(self, features: dict[TeamAbbr, FeatureDict]) -> None:
        """Load pre-computed team features (from feature engineering)."""
        self._team_features = features

    def predict(self, game: Game, features: FeatureDict | None = None) -> Prediction:
        """Predict game outcome from efficiency metrics.

        Uses a logistic model:
        P(home wins) = sigmoid(β₀ + β₁*net_epa_diff + β₂*situational + β₃*hfa)

        If matchup features are provided directly, use them.
        Otherwise, look up team features and compute differential.
        """
        if features is None:
            features = self._build_features(game)

        # Core metric: net EPA differential
        net_epa_diff = features.get("epa_diff", 0.0)

        # Situational adjustments
        rest_adv = features.get("rest_advantage", 0.0)
        travel = features.get("away_travel_miles", 0.0)
        dome_outdoors = features.get("dome_team_outdoors", 0.0)
        altitude = features.get("altitude_advantage", 0.0)
        weather_penalty = features.get("wind_chill_factor", 0.0)

        # Logistic regression coefficients (calibrated from historical data)
        # These are reasonable starting values; should be recalibrated via backtest
        coefficients = self._get_coefficients()

        logit = (
            coefficients["intercept"]  # Home-field baseline
            + coefficients["net_epa"] * net_epa_diff
            + coefficients["rest"] * rest_adv
            + coefficients["travel"] * (-travel / 1000.0)  # Negative = farther travel hurts away
            + coefficients["dome_outdoor"] * (-dome_outdoors)
            + coefficients["altitude"] * altitude
            + coefficients["weather"] * (-weather_penalty * 0.1)
        )

        home_prob = _sigmoid(logit)
        home_prob = max(0.02, min(0.98, home_prob))  # Clip extremes

        # Predicted spread from probability
        # Logistic approximation: spread ≈ -log(p/(1-p)) * scale_factor
        spread = -logit * self._spread_scale()

        return Prediction(
            game_id=game.game_id,
            sport=Sport(self.sport),
            model_name=self.name,
            home_win_prob=home_prob,
            away_win_prob=1.0 - home_prob,
            predicted_spread=spread,
            confidence=self._feature_confidence(features),
            features=features,
        )

    def backfill(self, games: list[Game], **kwargs) -> dict:
        """No backfill needed — this model is stateless given features."""
        return {"note": "Efficiency model is stateless; features come from feature engines."}

    def _build_features(self, game: Game) -> FeatureDict:
        """Build matchup features from stored team features."""
        home_f = self._team_features.get(game.home_team, {})
        away_f = self._team_features.get(game.away_team, {})

        return {
            "epa_diff": home_f.get("net_epa_per_play", 0.0) - away_f.get("net_epa_per_play", 0.0),
            "home_off_epa": home_f.get("off_epa_per_play", 0.0),
            "home_def_epa": home_f.get("def_epa_per_play", 0.0),
            "away_off_epa": away_f.get("off_epa_per_play", 0.0),
            "away_def_epa": away_f.get("def_epa_per_play", 0.0),
        }

    def _get_coefficients(self) -> dict[str, float]:
        """Logistic regression coefficients by sport.

        These are reasonable starting values calibrated against historical data.
        The ensemble + calibration layer will fine-tune the final output.
        """
        if self.sport == "nfl":
            return {
                "intercept": 0.10,      # ~55% home win rate baseline
                "net_epa": 8.0,         # Strong EPA signal
                "rest": 0.05,           # Rest days advantage
                "travel": -0.15,        # Travel penalty
                "dome_outdoor": -0.15,  # Dome team outdoors
                "altitude": 0.10,       # Denver altitude
                "weather": -0.05,       # Bad weather penalty
            }
        elif self.sport == "nba":
            return {
                "intercept": 0.12,      # ~57% home win rate
                "net_epa": 0.15,        # Net rating per 100 possessions
                "rest": 0.08,           # B2B matters more in NBA
                "travel": -0.10,
                "dome_outdoor": 0.0,    # All indoor
                "altitude": 0.15,       # Denver effect
                "weather": 0.0,
            }
        else:  # MLB
            return {
                "intercept": 0.04,      # ~53% home win rate
                "net_epa": 3.0,
                "rest": 0.02,
                "travel": -0.05,
                "dome_outdoor": -0.03,
                "altitude": 0.02,       # Coors effect
                "weather": -0.02,
            }

    def _spread_scale(self) -> float:
        """Scale factor to convert logit to point spread."""
        return {"nfl": 6.0, "nba": 8.0, "mlb": 2.0}.get(self.sport, 6.0)

    def _feature_confidence(self, features: FeatureDict) -> float:
        """Higher confidence when we have more features available."""
        available = sum(1 for v in features.values() if v != 0.0)
        total = max(len(features), 1)
        return min(0.9, 0.3 + 0.6 * available / total)


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    else:
        ex = math.exp(x)
        return ex / (1.0 + ex)
