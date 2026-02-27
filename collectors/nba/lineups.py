"""NBA lineup data collector for plus/minus analysis."""

from __future__ import annotations

from typing import Any

import pandas as pd
import structlog

from collectors.base import BaseCollector
from collectors.nba.game_logs import NBA_HEADERS, _safe_nba_call

logger = structlog.get_logger()


class NBALineupCollector(BaseCollector):
    """Collect NBA lineup-level stats (2-man through 5-man combos)."""
    sport = "nba"

    def collect(self, season: int | str, **kwargs: Any) -> pd.DataFrame:
        """Fetch 5-man lineup stats for a season.

        Returns DataFrame with columns including:
        GROUP_NAME, TEAM_ABBREVIATION, GP, MIN, PLUS_MINUS, NET_RATING, etc.
        """
        from nba_api.stats.endpoints import LeagueDashLineups

        season_str = self._normalize_season(season)
        group_quantity = kwargs.get("group_quantity", 5)

        self.log_progress("Fetching lineup data", season=season_str, size=group_quantity)

        result = _safe_nba_call(
            LeagueDashLineups,
            season=season_str,
            measure_type_detailed_defense="Advanced",
            group_quantity=group_quantity,
            per_mode_detailed="Per100Possessions",
            season_type_all_star="Regular Season",
        )

        if result is None:
            return pd.DataFrame()

        df = result.get_data_frames()[0]
        self.log_progress("Lineup data loaded", rows=len(df))
        return df

    def _normalize_season(self, season: int | str) -> str:
        if isinstance(season, str) and "-" in season:
            return season
        year = int(season)
        return f"{year}-{str(year + 1)[-2:]}"
