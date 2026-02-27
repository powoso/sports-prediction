"""Abstract base for feature engineering modules."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from core.types import FeatureDict, TeamAbbr


class BaseFeatureEngine(ABC):
    """Base class for sport-specific feature engineering.

    Each engine takes raw data and produces a dict of named features
    that feed into prediction models.
    """

    sport: str

    @abstractmethod
    def compute_features(self, team: TeamAbbr, season: Any, **kwargs: Any) -> FeatureDict:
        """Compute features for a team at a point in the season."""
        ...

    @abstractmethod
    def compute_matchup_features(
        self, home_team: TeamAbbr, away_team: TeamAbbr, season: Any, **kwargs: Any
    ) -> FeatureDict:
        """Compute features for a specific game matchup."""
        ...
