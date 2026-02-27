"""NFL red zone efficiency features.

Red zone performance (inside opponent's 20-yard line) is critical because:
- Teams that convert TDs instead of FGs score ~4 more points per trip
- Red zone efficiency has moderate year-to-year stability
- It captures goal-line play design and personnel advantages
"""

from __future__ import annotations

import pandas as pd

from core.types import FeatureDict, TeamAbbr


class NFLRedZoneEngine:
    def __init__(self, pbp: pd.DataFrame | None = None):
        self._pbp = pbp

    def set_pbp(self, pbp: pd.DataFrame) -> None:
        self._pbp = pbp

    def compute_features(
        self, team: TeamAbbr, season: int, through_week: int | None = None
    ) -> FeatureDict:
        """Red zone efficiency metrics for offense and defense."""
        if self._pbp is None:
            raise ValueError("PBP not loaded")

        pbp = self._pbp
        mask = (
            (pbp["season"] == season)
            & (pbp["season_type"] == "REG")
            & (pbp["play_type"].isin(["pass", "run"]))
            & (pbp["epa"].notna())
        )
        if through_week:
            mask &= pbp["week"] <= through_week

        plays = pbp.loc[mask]

        # Offensive red zone
        off_rz = plays[(plays["posteam"] == team) & (plays["yardline_100"] <= 20)]
        off_rz_td = off_rz["touchdown"].sum() if "touchdown" in off_rz.columns and len(off_rz) > 0 else 0
        off_rz_plays = len(off_rz)

        # Defensive red zone
        def_rz = plays[(plays["defteam"] == team) & (plays["yardline_100"] <= 20)]
        def_rz_td = def_rz["touchdown"].sum() if "touchdown" in def_rz.columns and len(def_rz) > 0 else 0
        def_rz_plays = len(def_rz)

        # Goal-to-go (inside 10)
        off_gtg = plays[(plays["posteam"] == team) & (plays["yardline_100"] <= 10)]
        off_gtg_td = off_gtg["touchdown"].sum() if "touchdown" in off_gtg.columns and len(off_gtg) > 0 else 0

        # Red zone EPA
        off_rz_epa = off_rz["epa"].mean() if len(off_rz) > 0 else 0.0
        def_rz_epa = def_rz["epa"].mean() if len(def_rz) > 0 else 0.0

        return {
            "off_rz_td_rate": off_rz_td / off_rz_plays if off_rz_plays > 0 else 0.0,
            "off_rz_epa": float(off_rz_epa),
            "off_rz_plays": float(off_rz_plays),
            "def_rz_td_rate": def_rz_td / def_rz_plays if def_rz_plays > 0 else 0.0,
            "def_rz_epa": float(def_rz_epa),
            "def_rz_plays": float(def_rz_plays),
            "off_gtg_td_rate": off_gtg_td / len(off_gtg) if len(off_gtg) > 0 else 0.0,
        }
