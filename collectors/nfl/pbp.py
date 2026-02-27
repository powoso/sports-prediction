"""NFL play-by-play data collector using nfl_data_py.

Fetches 370+ field play-by-play data from the nflverse repository.
Data available from 1999 to present, with EPA/WPA fields computed.
"""

from __future__ import annotations

from typing import Any

import nfl_data_py as nfl
import pandas as pd

from collectors.base import BaseCollector


class NFLPlayByPlayCollector(BaseCollector):
    sport = "nfl"

    def collect(self, season: int | str, **kwargs: Any) -> pd.DataFrame:
        """Fetch play-by-play data for one or more NFL seasons.

        Args:
            season: Single season year (e.g., 2024) or ignored if 'seasons' kwarg is set.
            **kwargs:
                seasons: List of years to fetch.
                columns: Specific columns to include (None = all 370+).
                downcast: Whether to downcast numeric types to save memory.

        Returns:
            DataFrame with one row per play, including EPA, WPA, CPOE fields.
        """
        seasons = kwargs.get("seasons", [int(season)])
        columns = kwargs.get("columns")
        downcast = kwargs.get("downcast", True)

        self.log_progress("Fetching play-by-play", seasons=seasons)
        pbp = nfl.import_pbp_data(seasons, columns=columns, downcast=downcast)
        self.log_progress("Play-by-play loaded", rows=len(pbp), seasons=seasons)
        return pbp

    def get_regular_season_plays(self, pbp: pd.DataFrame) -> pd.DataFrame:
        """Filter to regular season, real plays only (no timeouts, penalties-only, etc.)."""
        mask = (
            (pbp["season_type"] == "REG")
            & (pbp["play_type"].isin(["pass", "run"]))
            & (pbp["epa"].notna())
        )
        return pbp.loc[mask].copy()

    def get_game_summaries(self, pbp: pd.DataFrame) -> pd.DataFrame:
        """Aggregate play-by-play to per-game team summaries.

        Returns one row per team per game with:
        - total_epa, epa_per_play, pass_epa, rush_epa
        - success_rate (% of plays with EPA > 0)
        - total_plays, pass_plays, rush_plays
        """
        plays = self.get_regular_season_plays(pbp)

        # Offensive stats per team per game
        off = (
            plays.groupby(["game_id", "posteam", "season", "week"])
            .agg(
                total_epa=("epa", "sum"),
                epa_per_play=("epa", "mean"),
                success_rate=("epa", lambda x: (x > 0).mean()),
                total_plays=("epa", "count"),
                pass_epa=("epa", lambda x: x[plays.loc[x.index, "play_type"] == "pass"].sum()),
                rush_epa=("epa", lambda x: x[plays.loc[x.index, "play_type"] == "run"].sum()),
                pass_plays=("play_type", lambda x: (x == "pass").sum()),
                rush_plays=("play_type", lambda x: (x == "run").sum()),
            )
            .reset_index()
            .rename(columns={"posteam": "team"})
        )

        return off
