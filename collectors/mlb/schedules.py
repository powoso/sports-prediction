"""MLB schedule and standings collector."""

from __future__ import annotations

from typing import Any

import pandas as pd
import structlog

from collectors.base import BaseCollector

logger = structlog.get_logger()


class MLBScheduleCollector(BaseCollector):
    """Collect MLB schedules and standings via pybaseball."""
    sport = "mlb"

    def collect(self, season: int | str, **kwargs: Any) -> dict:
        """Fetch MLB standings for a season."""
        from pybaseball import standings

        year = int(season)
        self.log_progress("Fetching MLB standings", season=year)

        try:
            stand = standings(year)
            return {"standings": stand}
        except Exception as e:
            logger.warning("Failed to fetch standings", error=str(e))
            return {"standings": None}

    def collect_team_schedule(self, season: int, team: str) -> pd.DataFrame:
        """Fetch game-by-game schedule and results for a team."""
        from pybaseball import schedule_and_record

        self.log_progress("Fetching team schedule", season=season, team=team)
        return schedule_and_record(season, team)
