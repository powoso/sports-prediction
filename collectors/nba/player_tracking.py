"""NBA player tracking data collector.

Uses LeagueDashPtStats for Second Spectrum tracking data:
speed/distance, touches, drives, catch-and-shoot, defense, passing.
Available from 2013-14 season onwards.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import structlog

from collectors.base import BaseCollector
from collectors.nba.game_logs import NBA_HEADERS, _safe_nba_call

logger = structlog.get_logger()


class NBAPlayerTrackingCollector(BaseCollector):
    """Collect NBA player tracking stats from Second Spectrum data."""
    sport = "nba"

    # Available tracking metric types
    TRACKING_TYPES = [
        "SpeedDistance",
        "Possessions",
        "CatchShoot",
        "PullUpShot",
        "Defense",
        "Drives",
        "Passing",
        "Rebounding",
        "Efficiency",
    ]

    def collect(self, season: int | str, **kwargs: Any) -> dict[str, pd.DataFrame]:
        """Fetch all tracking data types for a season.

        Args:
            season: NBA season string.
            pt_measure_types: List of specific types to fetch (default: all).

        Returns:
            Dict of {tracking_type: DataFrame}
        """
        from nba_api.stats.endpoints import LeagueDashPtStats

        season_str = self._normalize_season(season)
        types = kwargs.get("pt_measure_types", self.TRACKING_TYPES)
        results: dict[str, pd.DataFrame] = {}

        for pt_type in types:
            self.log_progress("Fetching tracking data", season=season_str, type=pt_type)
            result = _safe_nba_call(
                LeagueDashPtStats,
                season=season_str,
                pt_measure_type=pt_type,
                per_mode_simple="PerGame",
                player_or_team="Team",
            )
            if result is not None:
                dfs = result.get_data_frames()
                if dfs:
                    results[pt_type] = dfs[0]

        self.log_progress("Tracking data loaded", types=len(results))
        return results

    def _normalize_season(self, season: int | str) -> str:
        if isinstance(season, str) and "-" in season:
            return season
        year = int(season)
        return f"{year}-{str(year + 1)[-2:]}"
