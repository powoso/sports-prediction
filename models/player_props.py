"""Hierarchical Bayesian model for player stat distributions.

For player prop markets (e.g., "Patrick Mahomes over 275.5 passing yards"),
we need to model the full distribution of player performance, not just
the mean. A hierarchical Bayesian approach:

1. Population level: league-wide prior for the stat (e.g., QB passing yards ~ N(230, 50))
2. Player level: player-specific parameters (e.g., Mahomes ~ N(280, 45))
3. Game level: matchup adjustments (opponent defense, weather, pace)

This produces a posterior predictive distribution from which we can
compute P(stat > line) for any line value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class PropPrediction:
    """Prediction for a player prop market."""
    player_name: str
    stat_type: str
    predicted_mean: float
    predicted_std: float
    line: float
    over_prob: float
    under_prob: float
    samples: int  # Number of historical games used


class PlayerPropModel:
    """Bayesian player prop prediction.

    Uses conjugate Normal-Normal model:
    - Prior: stat ~ N(mu_0, sigma_0^2)
    - Likelihood: observations ~ N(player_mean, sigma^2)
    - Posterior: player_mean ~ N(mu_n, sigma_n^2)

    Matchup adjustment is additive based on opponent's defensive rank.
    """

    # Population priors by stat type (mean, std)
    PRIORS: dict[str, tuple[float, float]] = {
        # NFL
        "passing_yards": (230.0, 55.0),
        "rushing_yards": (65.0, 30.0),
        "receiving_yards": (50.0, 35.0),
        "passing_tds": (1.6, 1.1),
        "completions": (22.0, 6.0),
        "receptions": (4.5, 2.5),
        # NBA
        "points": (15.0, 8.0),
        "rebounds": (5.0, 3.0),
        "assists": (3.5, 2.5),
        "three_pointers": (1.5, 1.2),
        "pts_rebs_asts": (23.0, 12.0),
        # MLB
        "hits": (1.0, 0.8),
        "total_bases": (1.5, 1.3),
        "strikeouts_pitcher": (5.5, 2.5),
        "earned_runs": (3.5, 2.0),
    }

    def predict_prop(
        self,
        player_name: str,
        stat_type: str,
        historical_values: list[float],
        line: float,
        matchup_adjustment: float = 0.0,
    ) -> PropPrediction:
        """Predict probability of over/under for a player prop.

        Args:
            player_name: Player identifier.
            stat_type: Type of stat (e.g., "passing_yards", "points").
            historical_values: Player's recent game-by-game stat values.
            line: The betting line (e.g., 275.5).
            matchup_adjustment: Additive adjustment for opponent quality.
                Positive = expect more (facing weak defense).
                Negative = expect less (facing strong defense).

        Returns:
            PropPrediction with over/under probabilities.
        """
        # Get population prior
        mu_0, sigma_0 = self.PRIORS.get(stat_type, (0.0, 10.0))

        if not historical_values:
            # No player data: use population prior
            pred_mean = mu_0 + matchup_adjustment
            pred_std = sigma_0
        else:
            # Bayesian update with player data
            n = len(historical_values)
            x_bar = np.mean(historical_values)
            s = np.std(historical_values, ddof=1) if n > 1 else sigma_0

            # Posterior parameters (conjugate Normal-Normal)
            sigma_0_sq = sigma_0 ** 2
            s_sq = s ** 2

            # Posterior precision = prior precision + data precision
            posterior_precision = 1.0 / sigma_0_sq + n / s_sq
            posterior_var = 1.0 / posterior_precision

            # Posterior mean = weighted average of prior mean and sample mean
            posterior_mean = posterior_var * (mu_0 / sigma_0_sq + n * x_bar / s_sq)

            # Predictive distribution includes both parameter uncertainty and observation noise
            pred_mean = posterior_mean + matchup_adjustment
            pred_std = math.sqrt(posterior_var + s_sq)

        # Compute P(stat > line)
        if pred_std > 0:
            z = (line - pred_mean) / pred_std
            under_prob = _normal_cdf(z)
            over_prob = 1.0 - under_prob
        else:
            over_prob = 1.0 if pred_mean > line else 0.0
            under_prob = 1.0 - over_prob

        return PropPrediction(
            player_name=player_name,
            stat_type=stat_type,
            predicted_mean=round(pred_mean, 1),
            predicted_std=round(pred_std, 1),
            line=line,
            over_prob=round(over_prob, 4),
            under_prob=round(under_prob, 4),
            samples=len(historical_values),
        )


def _normal_cdf(z: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
