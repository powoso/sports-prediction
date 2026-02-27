"""Vegas lines and odds data collection.

Sources:
- nfl_data_py: Historical NFL game lines (free, no key)
- The Odds API: Live lines for all sports (free tier: 500 credits/month)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx
import nfl_data_py as nfl
import pandas as pd
import structlog

from collectors.base import BaseCollector
from config.settings import settings
from core.models import VegasLine

logger = structlog.get_logger()

ODDS_API_BASE = "https://api.the-odds-api.com/v4"
SPORT_KEYS = {
    "nfl": "americanfootball_nfl",
    "nba": "basketball_nba",
    "mlb": "baseball_mlb",
}


class NFLHistoricalLinesCollector(BaseCollector):
    """Historical NFL game lines from nfl_data_py (free, unlimited)."""
    sport = "nfl"

    def collect(self, season: int | str, **kwargs: Any) -> pd.DataFrame:
        seasons = kwargs.get("seasons", [int(season)])
        self.log_progress("Fetching historical NFL lines", seasons=seasons)
        lines = nfl.import_sc_lines(seasons)
        self.log_progress("Lines loaded", rows=len(lines))
        return lines

    def to_vegas_lines(self, df: pd.DataFrame) -> list[VegasLine]:
        """Convert nfl_data_py lines DataFrame to VegasLine objects."""
        lines = []
        for _, row in df.iterrows():
            game_id = str(row.get("game_id", ""))
            spread = row.get("spread_line")
            total = row.get("total_line")

            if pd.isna(spread) and pd.isna(total):
                continue

            lines.append(VegasLine(
                game_id=game_id,
                source="nfl_data_py",
                spread=float(spread) if pd.notna(spread) else None,
                total=float(total) if pd.notna(total) else None,
                home_ml=None,
                away_ml=None,
            ))
        return lines


class NFLWinTotalsCollector(BaseCollector):
    """NFL season win total over/under lines."""
    sport = "nfl"

    def collect(self, season: int | str, **kwargs: Any) -> pd.DataFrame:
        seasons = kwargs.get("seasons", [int(season)])
        self.log_progress("Fetching NFL win totals", seasons=seasons)
        return nfl.import_win_totals(seasons)


class LiveOddsCollector:
    """Fetch live odds from The Odds API for any sport.

    Free tier: 500 credits/month.
    Cost per request: ~3 credits (1 sport × 1 region × 3 markets).
    """

    async def fetch_odds(
        self,
        sport: str,
        regions: str = "us",
        markets: str = "h2h,spreads,totals",
        client: httpx.AsyncClient | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch current odds for a sport.

        Args:
            sport: "nfl", "nba", or "mlb"
            regions: Comma-separated regions (us, uk, eu, au)
            markets: Comma-separated market types (h2h, spreads, totals)

        Returns:
            List of event dicts with nested bookmaker odds.
        """
        api_key = settings.odds_api_key
        if not api_key:
            logger.warning("No Odds API key configured, skipping live odds fetch")
            return []

        sport_key = SPORT_KEYS.get(sport)
        if not sport_key:
            logger.warning("Unknown sport for Odds API", sport=sport)
            return []

        should_close = False
        if client is None:
            client = httpx.AsyncClient()
            should_close = True

        try:
            resp = await client.get(
                f"{ODDS_API_BASE}/sports/{sport_key}/odds",
                params={"apiKey": api_key, "regions": regions, "markets": markets},
                timeout=15.0,
            )
            resp.raise_for_status()
            events = resp.json()

            # Log remaining credits from headers
            remaining = resp.headers.get("x-requests-remaining", "?")
            used = resp.headers.get("x-requests-used", "?")
            logger.info("Odds API call", sport=sport, events=len(events),
                       credits_remaining=remaining, credits_used=used)

            return events
        except httpx.HTTPError as e:
            logger.error("Odds API error", sport=sport, error=str(e))
            return []
        finally:
            if should_close:
                await client.aclose()

    def parse_moneylines(self, events: list[dict]) -> list[VegasLine]:
        """Extract moneyline + spread + total from Odds API response."""
        lines = []
        for event in events:
            game_id = event.get("id", "")
            home = event.get("home_team", "")
            away = event.get("away_team", "")
            commence = event.get("commence_time", "")

            for bookmaker in event.get("bookmakers", [])[:1]:  # Use first bookmaker
                source = bookmaker.get("key", "unknown")
                spread = total = home_ml = away_ml = None

                for market in bookmaker.get("markets", []):
                    key = market.get("key")
                    outcomes = market.get("outcomes", [])

                    if key == "h2h":
                        for o in outcomes:
                            if o.get("name") == home:
                                home_ml = o.get("price")
                            elif o.get("name") == away:
                                away_ml = o.get("price")

                    elif key == "spreads":
                        for o in outcomes:
                            if o.get("name") == home:
                                spread = o.get("point")

                    elif key == "totals":
                        for o in outcomes:
                            if o.get("name") == "Over":
                                total = o.get("point")

                lines.append(VegasLine(
                    game_id=game_id,
                    source=source,
                    spread=float(spread) if spread is not None else None,
                    total=float(total) if total is not None else None,
                    home_ml=int(home_ml) if home_ml is not None else None,
                    away_ml=int(away_ml) if away_ml is not None else None,
                ))

        return lines
