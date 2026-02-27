"""NFL referee/official data collector."""

from __future__ import annotations

from typing import Any

import nfl_data_py as nfl
import pandas as pd

from collectors.base import BaseCollector


class NFLOfficialsCollector(BaseCollector):
    sport = "nfl"

    def collect(self, season: int | str, **kwargs: Any) -> pd.DataFrame:
        """Fetch referee assignments for games.

        Returns DataFrame with game_id, referee name, and position.
        """
        seasons = kwargs.get("seasons", [int(season)])
        self.log_progress("Fetching officials data", seasons=seasons)
        officials = nfl.import_officials(seasons)
        self.log_progress("Officials loaded", rows=len(officials))
        return officials

    def compute_referee_tendencies(self, officials: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
        """Compute referee tendencies: penalty rates, scoring averages.

        Joins officials to play-by-play data to find which refs correlate with
        higher/lower scoring, more/fewer penalties, etc.
        """
        if "referee" not in officials.columns or pbp.empty:
            return pd.DataFrame()

        # Get unique referee per game
        ref_games = officials.drop_duplicates(subset=["game_id"]).set_index("game_id")

        # Aggregate game-level stats from PBP
        game_stats = (
            pbp.groupby("game_id")
            .agg(
                total_penalties=("penalty", lambda x: x.sum() if "penalty" in pbp.columns else 0),
                total_points=("posteam_score_post", "max"),
            )
            .reset_index()
        )

        # Join
        merged = game_stats.merge(ref_games[["referee"]], left_on="game_id", right_index=True, how="inner")

        # Aggregate by referee
        ref_tendencies = (
            merged.groupby("referee")
            .agg(
                games=("game_id", "count"),
                avg_penalties=("total_penalties", "mean"),
                avg_total_points=("total_points", "mean"),
            )
            .reset_index()
        )

        return ref_tendencies
