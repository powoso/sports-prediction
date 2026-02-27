"""Abstract base for sport prediction models."""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.models import Game, Prediction
from core.types import FeatureDict


class BaseSportModel(ABC):
    """Base interface for any model that produces game-level predictions.

    Each model takes a game + features and returns a Prediction with
    calibrated win probabilities.
    """

    name: str

    @abstractmethod
    def predict(self, game: Game, features: FeatureDict) -> Prediction:
        """Produce a prediction for a single game."""
        ...

    @abstractmethod
    def backfill(self, games: list[Game], **kwargs) -> dict:
        """Process historical games to build/update model state.

        Returns summary stats (games processed, etc.)
        """
        ...
