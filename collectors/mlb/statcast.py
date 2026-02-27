"""MLB Statcast pitch-level data collector via pybaseball.

Statcast tracks every pitch with 90+ fields including:
- Pitch physics: velocity, spin rate, movement, release point
- Batted ball: exit velocity, launch angle, distance, expected metrics
- Expected outcomes: xBA, xwOBA, xSLG (based on batted ball quality)

Data available from 2008 (full Statcast from 2015).
30,000 row limit per query; pybaseball auto-splits large date ranges.
Always enable caching for production use.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import structlog

from collectors.base import BaseCollector

logger = structlog.get_logger()


class MLBStatcastCollector(BaseCollector):
    """Collect Statcast pitch-level data."""
    sport = "mlb"

    def __init__(self, enable_cache: bool = True):
        if enable_cache:
            try:
                import pybaseball
                pybaseball.cache.enable()
            except Exception:
                pass

    def collect(self, season: int | str, **kwargs: Any) -> pd.DataFrame:
        """Fetch Statcast data for a date range or full season.

        Args:
            season: Year (e.g., 2024)
            **kwargs:
                start_dt: Start date "YYYY-MM-DD" (default: April 1)
                end_dt: End date "YYYY-MM-DD" (default: October 31)

        Returns:
            DataFrame with one row per pitch (~700K per full season).
        """
        from pybaseball import statcast

        year = int(season)
        start_dt = kwargs.get("start_dt", f"{year}-04-01")
        end_dt = kwargs.get("end_dt", f"{year}-10-31")

        self.log_progress("Fetching Statcast data", start=start_dt, end=end_dt)
        data = statcast(start_dt=start_dt, end_dt=end_dt)
        self.log_progress("Statcast loaded", rows=len(data))
        return data

    def collect_pitcher(self, player_id: int, season: int, **kwargs: Any) -> pd.DataFrame:
        """Fetch Statcast data for a specific pitcher."""
        from pybaseball import statcast_pitcher

        year = int(season)
        start_dt = kwargs.get("start_dt", f"{year}-04-01")
        end_dt = kwargs.get("end_dt", f"{year}-10-31")

        return statcast_pitcher(start_dt=start_dt, end_dt=end_dt, player_id=player_id)

    def collect_batter(self, player_id: int, season: int, **kwargs: Any) -> pd.DataFrame:
        """Fetch Statcast data for a specific batter."""
        from pybaseball import statcast_batter

        year = int(season)
        start_dt = kwargs.get("start_dt", f"{year}-04-01")
        end_dt = kwargs.get("end_dt", f"{year}-10-31")

        return statcast_batter(start_dt=start_dt, end_dt=end_dt, player_id=player_id)


class MLBTeamStatsCollector(BaseCollector):
    """Collect team-level batting and pitching stats from FanGraphs."""
    sport = "mlb"

    def collect(self, season: int | str, **kwargs: Any) -> dict[str, pd.DataFrame]:
        """Fetch team batting and pitching stats.

        Returns dict with 'batting' and 'pitching' DataFrames (334 columns each).
        """
        from pybaseball import team_batting, team_pitching

        year = int(season)
        self.log_progress("Fetching FanGraphs team stats", season=year)

        batting = team_batting(year)
        pitching = team_pitching(year)

        self.log_progress("Team stats loaded", batting_rows=len(batting), pitching_rows=len(pitching))
        return {"batting": batting, "pitching": pitching}
