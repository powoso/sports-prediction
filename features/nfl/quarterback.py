"""NFL quarterback-specific features.

QB play is the single largest predictor of team success in the NFL.
EPA per dropback, completion probability over expected (CPOE), and
air yards metrics capture passing efficiency independent of supporting cast.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.types import FeatureDict, TeamAbbr


class NFLQuarterbackEngine:
    """Compute QB-specific EPA and advanced metrics from play-by-play."""

    def __init__(self, pbp: pd.DataFrame | None = None):
        self._pbp = pbp

    def set_pbp(self, pbp: pd.DataFrame) -> None:
        self._pbp = pbp

    def compute_qb_features(
        self,
        team: TeamAbbr,
        season: int,
        through_week: int | None = None,
    ) -> FeatureDict:
        """Compute QB-level features for a team's primary starter.

        Features:
        - qb_epa_per_dropback: EPA on pass plays (best single QB metric)
        - cpoe: Completion % over expected (from nflverse NGS data)
        - air_yards_per_attempt: Average intended air yards
        - sack_rate: Sacks / (pass attempts + sacks)
        - pressure_rate: Approximated from sack + scramble + hurry data
        - qb_scramble_rate: How often QB scrambles
        """
        if self._pbp is None:
            raise ValueError("PBP not loaded")

        pbp = self._pbp
        mask = (
            (pbp["season"] == season)
            & (pbp["season_type"] == "REG")
            & (pbp["posteam"] == team)
            & (pbp["qb_dropback"] == 1)
            & (pbp["epa"].notna())
        )
        if through_week is not None:
            mask &= pbp["week"] <= through_week

        dropbacks = pbp.loc[mask]
        if dropbacks.empty:
            return self._default_features()

        # Core EPA
        qb_epa = dropbacks["epa"].mean()

        # CPOE (completion % over expected) - from nflverse data
        cpoe = 0.0
        if "cpoe" in dropbacks.columns:
            cpoe_vals = dropbacks["cpoe"].dropna()
            cpoe = cpoe_vals.mean() if len(cpoe_vals) > 0 else 0.0

        # Air yards
        air_yards = 0.0
        if "air_yards" in dropbacks.columns:
            ay_vals = dropbacks["air_yards"].dropna()
            air_yards = ay_vals.mean() if len(ay_vals) > 0 else 0.0

        # Sack rate
        sacks = dropbacks["sack"].sum() if "sack" in dropbacks.columns else 0
        pass_attempts = len(dropbacks)
        sack_rate = sacks / pass_attempts if pass_attempts > 0 else 0.0

        # Scramble rate
        scrambles = dropbacks["qb_scramble"].sum() if "qb_scramble" in dropbacks.columns else 0
        scramble_rate = scrambles / pass_attempts if pass_attempts > 0 else 0.0

        # Yards after catch
        yac = 0.0
        if "yards_after_catch" in dropbacks.columns:
            yac_vals = dropbacks["yards_after_catch"].dropna()
            yac = yac_vals.mean() if len(yac_vals) > 0 else 0.0

        # Time to throw proxy: completions with low air yards
        deep_rate = 0.0
        if "air_yards" in dropbacks.columns:
            deep = dropbacks["air_yards"].dropna()
            deep_rate = (deep >= 20).mean() if len(deep) > 0 else 0.0

        return {
            "qb_epa_per_dropback": float(qb_epa),
            "cpoe": float(cpoe),
            "air_yards_per_attempt": float(air_yards),
            "sack_rate": float(sack_rate),
            "scramble_rate": float(scramble_rate),
            "yac_per_completion": float(yac),
            "deep_pass_rate": float(deep_rate),
            "dropback_count": float(pass_attempts),
        }

    def _default_features(self) -> FeatureDict:
        return {
            "qb_epa_per_dropback": 0.0,
            "cpoe": 0.0,
            "air_yards_per_attempt": 8.0,
            "sack_rate": 0.07,
            "scramble_rate": 0.05,
            "yac_per_completion": 4.5,
            "deep_pass_rate": 0.10,
            "dropback_count": 0.0,
        }
