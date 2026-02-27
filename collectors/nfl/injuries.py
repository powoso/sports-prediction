"""NFL injury report collector."""

from __future__ import annotations

from typing import Any

import nfl_data_py as nfl
import pandas as pd

from collectors.base import BaseCollector


class NFLInjuryCollector(BaseCollector):
    sport = "nfl"

    def collect(self, season: int | str, **kwargs: Any) -> pd.DataFrame:
        """Fetch weekly injury reports.

        Returns DataFrame with columns:
            season, week, team, player_name, position, report_status,
            practice_status (Full/Limited/DNP), injury type
        """
        seasons = kwargs.get("seasons", [int(season)])
        self.log_progress("Fetching injury reports", seasons=seasons)
        injuries = nfl.import_injuries(seasons)
        self.log_progress("Injuries loaded", rows=len(injuries))
        return injuries

    def get_active_injuries(self, injuries: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
        """Filter to players with injury designations for a specific week."""
        mask = (
            (injuries["season"] == season)
            & (injuries["week"] == week)
            & (injuries["report_status"].notna())
        )
        return injuries.loc[mask].copy()

    def compute_injury_impact(self, injuries: pd.DataFrame, season: int, week: int) -> dict[str, float]:
        """Estimate injury impact per team as a fraction of key players missing.

        Returns dict of {team_abbr: injury_severity_score} where higher = more injured.
        Simple heuristic: OUT=1.0, Doubtful=0.75, Questionable=0.5, Probable=0.1
        Weighted by position importance: QB=3.0, all others=1.0
        """
        active = self.get_active_injuries(injuries, season, week)
        if active.empty:
            return {}

        status_weights = {"Out": 1.0, "Doubtful": 0.75, "Questionable": 0.5, "Probable": 0.1}
        position_weights = {"QB": 3.0, "LT": 1.5, "RT": 1.5, "WR": 1.2, "CB": 1.2, "EDGE": 1.2}

        team_impact: dict[str, float] = {}
        for _, row in active.iterrows():
            team = str(row.get("team", ""))
            status = str(row.get("report_status", ""))
            position = str(row.get("position", ""))

            s_weight = status_weights.get(status, 0.25)
            p_weight = position_weights.get(position, 1.0)
            team_impact[team] = team_impact.get(team, 0.0) + s_weight * p_weight

        return team_impact
