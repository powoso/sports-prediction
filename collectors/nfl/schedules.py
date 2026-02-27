"""NFL schedule, roster, and depth chart collector."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import nfl_data_py as nfl
import pandas as pd

from collectors.base import BaseCollector
from core.enums import VenueType
from core.models import Game, GameWeather
from data.stadiums import NFL_STADIUMS


class NFLScheduleCollector(BaseCollector):
    sport = "nfl"

    def collect(self, season: int | str, **kwargs: Any) -> list[Game]:
        """Fetch NFL schedule and convert to Game objects."""
        seasons = kwargs.get("seasons", [int(season)])
        self.log_progress("Fetching schedules", seasons=seasons)
        sched_df = nfl.import_schedules(seasons)
        self.log_progress("Schedules loaded", rows=len(sched_df))
        return self._to_games(sched_df)

    def _to_games(self, df: pd.DataFrame) -> list[Game]:
        games = []
        for _, row in df.iterrows():
            home = str(row.get("home_team", ""))
            away = str(row.get("away_team", ""))
            stadium = NFL_STADIUMS.get(home)
            venue_type = stadium.venue_type if stadium else VenueType.OUTDOOR

            home_score = row.get("home_score")
            away_score = row.get("away_score")
            is_completed = pd.notna(home_score) and pd.notna(away_score)

            game_date = row.get("gameday")
            if isinstance(game_date, str):
                game_date = datetime.strptime(game_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            elif hasattr(game_date, "to_pydatetime"):
                game_date = game_date.to_pydatetime().replace(tzinfo=timezone.utc)
            else:
                game_date = datetime.now(timezone.utc)

            game_type = str(row.get("game_type", "REG"))

            games.append(Game(
                game_id=str(row.get("game_id", f"{row.get('season')}_{row.get('week')}_{away}_{home}")),
                sport="nfl",
                season=int(row.get("season", 0)),
                week=int(row.get("week", 0)) if pd.notna(row.get("week")) else None,
                game_date=game_date,
                home_team=home,
                away_team=away,
                home_score=int(home_score) if is_completed else None,
                away_score=int(away_score) if is_completed else None,
                is_playoff=game_type not in ("REG",),
                is_completed=is_completed,
                venue=stadium.name if stadium else "",
                venue_type=venue_type,
            ))
        return games


class NFLRosterCollector(BaseCollector):
    sport = "nfl"

    def collect(self, season: int | str, **kwargs: Any) -> pd.DataFrame:
        """Fetch seasonal rosters."""
        seasons = kwargs.get("seasons", [int(season)])
        self.log_progress("Fetching rosters", seasons=seasons)
        return nfl.import_seasonal_rosters(seasons)


class NFLDepthChartCollector(BaseCollector):
    sport = "nfl"

    def collect(self, season: int | str, **kwargs: Any) -> pd.DataFrame:
        """Fetch depth charts."""
        seasons = kwargs.get("seasons", [int(season)])
        self.log_progress("Fetching depth charts", seasons=seasons)
        return nfl.import_depth_charts(seasons)
