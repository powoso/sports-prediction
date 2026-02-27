"""Type aliases for the sports prediction system."""

from __future__ import annotations

from typing import TypeAlias

# Team abbreviation (e.g., "KC", "LAL", "NYY")
TeamAbbr: TypeAlias = str

# Season identifier — int for NFL/MLB (2024), str for NBA ("2024-25")
SeasonId: TypeAlias = int | str

# Probability 0.0-1.0
Probability: TypeAlias = float

# Feature vector for a game
FeatureDict: TypeAlias = dict[str, float]
