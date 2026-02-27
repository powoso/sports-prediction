"""Ensemble model combining Elo, efficiency, and situational predictions.

The ensemble uses inverse-RMSE weighting (adapted from weather-edge):
models that have been more accurate recently get higher weight.
The final output is calibrated via Platt scaling to ensure probabilities
are well-calibrated (e.g., events predicted at 70% happen ~70% of the time).
"""

from __future__ import annotations

from core.enums import Sport
from core.models import Game, Prediction
from core.types import FeatureDict
from config.settings import settings
from models.base import BaseSportModel
from models.calibration import PlattCalibrator


class EnsemblePredictor(BaseSportModel):
    """Combines multiple model predictions into a single calibrated output."""

    name = "ensemble"

    def __init__(
        self,
        models: list[BaseSportModel],
        sport: str = "nfl",
        weights: dict[str, float] | None = None,
    ):
        """
        Args:
            models: List of sub-models (Elo, efficiency, etc.)
            sport: Sport key for this ensemble.
            weights: Optional model name → weight mapping. If None, uses settings defaults.
        """
        self.sport = sport
        self.models = models
        self.calibrator = PlattCalibrator()
        self._weights = weights or self._default_weights()

    def predict(self, game: Game, features: FeatureDict | None = None) -> Prediction:
        """Generate ensemble prediction by combining sub-model outputs.

        Steps:
        1. Get prediction from each sub-model
        2. Weighted average of probabilities
        3. Platt scaling calibration (if fitted)
        4. Return calibrated prediction with all sub-model features
        """
        sub_predictions: list[Prediction] = []
        for model in self.models:
            try:
                pred = model.predict(game, features)
                sub_predictions.append(pred)
            except Exception:
                continue

        if not sub_predictions:
            return Prediction(
                game_id=game.game_id,
                sport=Sport(self.sport),
                model_name=self.name,
                home_win_prob=0.5,
                away_win_prob=0.5,
                confidence=0.1,
            )

        # Weighted average
        total_weight = 0.0
        weighted_prob = 0.0
        weighted_spread = 0.0
        all_features: FeatureDict = {}

        for pred in sub_predictions:
            w = self._weights.get(pred.model_name, 1.0 / len(sub_predictions))
            weighted_prob += pred.home_win_prob * w
            if pred.predicted_spread is not None:
                weighted_spread += pred.predicted_spread * w
            total_weight += w

            # Collect features from all sub-models
            for k, v in pred.features.items():
                all_features[f"{pred.model_name}_{k}"] = v

        if total_weight > 0:
            weighted_prob /= total_weight
            weighted_spread /= total_weight

        # Calibrate if calibrator is fitted
        calibrated_prob = self.calibrator.calibrate(weighted_prob)

        # Clip to reasonable range
        calibrated_prob = max(0.02, min(0.98, calibrated_prob))

        # Confidence is the weighted average of sub-model confidences
        avg_confidence = sum(
            p.confidence * self._weights.get(p.model_name, 1.0 / len(sub_predictions))
            for p in sub_predictions
        ) / total_weight if total_weight > 0 else 0.5

        # Store sub-model probabilities in features
        for pred in sub_predictions:
            all_features[f"{pred.model_name}_prob"] = pred.home_win_prob

        return Prediction(
            game_id=game.game_id,
            sport=Sport(self.sport),
            model_name=self.name,
            home_win_prob=calibrated_prob,
            away_win_prob=1.0 - calibrated_prob,
            predicted_spread=weighted_spread,
            confidence=avg_confidence,
            features=all_features,
        )

    def backfill(self, games: list[Game], **kwargs) -> dict:
        """Backfill all sub-models, then fit calibrator on predictions vs outcomes."""
        results = {}
        for model in self.models:
            r = model.backfill(games, **kwargs)
            results[model.name] = r

        # After backfill, generate predictions for all games and fit calibrator
        predictions = []
        outcomes = []
        for game in games:
            if not game.is_completed or game.home_score is None or game.away_score is None:
                continue
            try:
                pred = self.predict(game)
                predictions.append(pred.home_win_prob)
                outcomes.append(1.0 if game.home_score > game.away_score else 0.0)
            except Exception:
                continue

        if len(predictions) >= 50:
            self.calibrator.fit(predictions, outcomes)
            results["calibration"] = {"samples": len(predictions), "fitted": True}
        else:
            results["calibration"] = {"samples": len(predictions), "fitted": False}

        return results

    def update_weights_from_rmse(self, model_rmses: dict[str, float]) -> None:
        """Update model weights using inverse-RMSE (weather-edge pattern).

        Models with lower RMSE get higher weight.
        """
        if not model_rmses:
            return

        # Inverse RMSE weighting
        inv_rmses = {name: 1.0 / rmse for name, rmse in model_rmses.items() if rmse > 0}
        total_inv = sum(inv_rmses.values())

        if total_inv > 0:
            self._weights = {name: inv / total_inv for name, inv in inv_rmses.items()}

    def _default_weights(self) -> dict[str, float]:
        """Default weights from settings."""
        return {
            "elo": settings.elo_weight,
            "efficiency": settings.efficiency_weight,
        }
