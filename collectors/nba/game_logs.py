"""NBA game log and advanced box score collector via nba_api.

Key considerations for nba_api:
- NBA.com rate-limits aggressively (1-3 seconds between requests)
- Requires browser-like headers to avoid 403 errors
- Blocks cloud provider IP ranges (must run locally or with proxy)
- Some endpoints return data in nested result sets
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import structlog

from collectors.base import BaseCollector
from config.settings import settings
from core.enums import VenueType
from core.models import Game

logger = structlog.get_logger()

# Browser headers required by NBA.com
NBA_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
}


def _safe_nba_call(func, *args, sleep: float | None = None, **kwargs):
    """Wrapper that adds sleep between nba_api calls and handles errors."""
    sleep_time = sleep or settings.nba_api_sleep_seconds
    time.sleep(sleep_time)
    try:
        return func(*args, headers=NBA_HEADERS, **kwargs)
    except Exception as e:
        logger.warning("nba_api call failed", func=func.__name__, error=str(e))
        return None


class NBAGameLogCollector(BaseCollector):
    """Collect NBA team game logs with results and basic stats."""
    sport = "nba"

    def collect(self, season: int | str, **kwargs: Any) -> list[Game]:
        """Fetch all games for an NBA season.

        Args:
            season: NBA season string like "2024-25" or just the starting year (2024).

        Returns:
            List of Game objects with scores and dates.
        """
        from nba_api.stats.endpoints import LeagueGameLog

        season_str = self._normalize_season(season)
        self.log_progress("Fetching NBA game logs", season=season_str)

        result = _safe_nba_call(
            LeagueGameLog,
            season=season_str,
            season_type_all_star="Regular Season",
        )
        if result is None:
            return []

        df = result.get_data_frames()[0]
        self.log_progress("NBA game logs loaded", rows=len(df))
        return self._to_games(df, season_str)

    def _to_games(self, df: pd.DataFrame, season_str: str) -> list[Game]:
        """Convert NBA game log DataFrame to Game objects.

        nba_api returns one row per team per game, so we need to pair
        home and away rows for the same GAME_ID.
        """
        games_dict: dict[str, dict] = {}

        for _, row in df.iterrows():
            game_id = str(row.get("GAME_ID", ""))
            matchup = str(row.get("MATCHUP", ""))
            team = str(row.get("TEAM_ABBREVIATION", ""))
            pts = row.get("PTS")
            game_date = str(row.get("GAME_DATE", ""))

            is_home = "@" not in matchup
            wl = str(row.get("WL", ""))

            if game_id not in games_dict:
                games_dict[game_id] = {"game_date": game_date, "season": season_str}

            if is_home:
                games_dict[game_id]["home_team"] = team
                games_dict[game_id]["home_score"] = int(pts) if pd.notna(pts) else None
            else:
                games_dict[game_id]["away_team"] = team
                games_dict[game_id]["away_score"] = int(pts) if pd.notna(pts) else None

        games = []
        for gid, data in games_dict.items():
            if "home_team" not in data or "away_team" not in data:
                continue

            game_date = data.get("game_date", "")
            try:
                dt = datetime.strptime(game_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            except (ValueError, TypeError):
                dt = datetime.now(timezone.utc)

            home_score = data.get("home_score")
            away_score = data.get("away_score")

            games.append(Game(
                game_id=gid,
                sport="nba",
                season=data.get("season", season_str),
                week=None,
                game_date=dt,
                home_team=data.get("home_team", ""),
                away_team=data.get("away_team", ""),
                home_score=home_score,
                away_score=away_score,
                is_completed=home_score is not None and away_score is not None,
                venue_type=VenueType.INDOOR,
            ))

        return games

    def _normalize_season(self, season: int | str) -> str:
        """Convert season to NBA format: '2024-25'."""
        if isinstance(season, str) and "-" in season:
            return season
        year = int(season)
        return f"{year}-{str(year + 1)[-2:]}"


class NBAAdvancedStatsCollector(BaseCollector):
    """Collect team-level advanced stats (OffRtg, DefRtg, NetRtg, pace, Four Factors)."""
    sport = "nba"

    def collect(self, season: int | str, **kwargs: Any) -> pd.DataFrame:
        """Fetch league-wide team advanced stats.

        Returns DataFrame with columns including:
        OFF_RATING, DEF_RATING, NET_RATING, PACE, EFG_PCT, TM_TOV_PCT,
        OREB_PCT, FTA_RATE, OPP_EFG_PCT, OPP_TOV_PCT, etc.
        """
        from nba_api.stats.endpoints import LeagueDashTeamStats

        season_str = self._normalize_season(season)
        self.log_progress("Fetching NBA advanced stats", season=season_str)

        result = _safe_nba_call(
            LeagueDashTeamStats,
            season=season_str,
            measure_type_detailed_defense="Advanced",
            season_type_all_star="Regular Season",
            per_mode_detailed="PerGame",
        )
        if result is None:
            return pd.DataFrame()

        df = result.get_data_frames()[0]
        self.log_progress("NBA advanced stats loaded", rows=len(df))
        return df

    def _normalize_season(self, season: int | str) -> str:
        if isinstance(season, str) and "-" in season:
            return season
        year = int(season)
        return f"{year}-{str(year + 1)[-2:]}"


class NBABoxScoreCollector(BaseCollector):
    """Collect per-game advanced box scores (for opponent-adjusted ratings)."""
    sport = "nba"

    def collect_game(self, game_id: str) -> dict | None:
        """Fetch advanced box score for a single game.

        Returns dict with home/away team ratings for that game.
        """
        from nba_api.stats.endpoints import BoxScoreAdvancedV2

        result = _safe_nba_call(BoxScoreAdvancedV2, game_id=game_id)
        if result is None:
            return None

        team_df = result.get_data_frames()[1]  # Team stats (index 1)
        if team_df.empty:
            return None

        data = {}
        for _, row in team_df.iterrows():
            team = str(row.get("TEAM_ABBREVIATION", ""))
            data[team] = {
                "off_rating": float(row.get("OFF_RATING", 0)),
                "def_rating": float(row.get("DEF_RATING", 0)),
                "net_rating": float(row.get("NET_RATING", 0)),
                "pace": float(row.get("PACE", 0)),
                "efg_pct": float(row.get("EFG_PCT", 0)),
                "ts_pct": float(row.get("TS_PCT", 0)),
                "ast_ratio": float(row.get("AST_RATIO", 0)),
                "reb_pct": float(row.get("REB_PCT", 0)),
            }

        return data

    def collect(self, season: int | str, **kwargs: Any) -> Any:
        raise NotImplementedError("Use collect_game() for per-game box scores")
