"""NBA schedule and standings collector."""

from __future__ import annotations

import time
from typing import Any

import structlog

from collectors.base import BaseCollector
from collectors.nba.game_logs import NBA_HEADERS, _safe_nba_call
from config.settings import settings

logger = structlog.get_logger()


class NBAScheduleCollector(BaseCollector):
    """Fetch NBA schedule, standings, and scoreboard data."""
    sport = "nba"

    def collect(self, season: int | str, **kwargs: Any) -> dict:
        """Fetch current standings and today's scoreboard.

        Returns dict with 'standings' and 'scoreboard' DataFrames.
        """
        from nba_api.stats.endpoints import LeagueStandingsV3

        season_str = self._normalize_season(season)
        self.log_progress("Fetching NBA standings", season=season_str)

        result = _safe_nba_call(
            LeagueStandingsV3,
            season=season_str,
            season_type="Regular Season",
        )

        standings = None
        if result is not None:
            dfs = result.get_data_frames()
            if dfs:
                standings = dfs[0]

        return {"standings": standings}

    def get_todays_games(self) -> list[dict]:
        """Fetch today's NBA games from live scoreboard."""
        from nba_api.live.nba.endpoints import ScoreBoard

        try:
            board = ScoreBoard()
            games = board.get_dict().get("scoreboard", {}).get("games", [])
            return games
        except Exception as e:
            logger.warning("Failed to fetch NBA scoreboard", error=str(e))
            return []

    def _normalize_season(self, season: int | str) -> str:
        if isinstance(season, str) and "-" in season:
            return season
        year = int(season)
        return f"{year}-{str(year + 1)[-2:]}"
