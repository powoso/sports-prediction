"""Prediction market price collector for Kalshi and Polymarket.

Uses public APIs (no auth required for reading market data):
- Kalshi: api.elections.kalshi.com/trade-api/v2
- Polymarket: gamma-api.polymarket.com
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx
import structlog

from core.enums import MarketType, Platform
from core.models import MarketPrice

logger = structlog.get_logger()

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
POLYMARKET_GAMMA_BASE = "https://gamma-api.polymarket.com"

# Series tickers for sports on Kalshi (these may change)
KALSHI_SPORT_SERIES = {
    "nfl": ["NFLGAME", "NFLWIN", "NFLSB"],
    "nba": ["NBAGAME", "NBAWIN", "NBAFINALS"],
    "mlb": ["MLBGAME", "MLBWIN", "MLBWS"],
}


class KalshiPriceCollector:
    """Fetch sports contract prices from Kalshi public API."""

    async def fetch_markets(
        self,
        sport: str | None = None,
        status: str = "open",
        client: httpx.AsyncClient | None = None,
    ) -> list[MarketPrice]:
        """Fetch active sports markets from Kalshi.

        Args:
            sport: Filter by sport ("nfl", "nba", "mlb") or None for all
            status: Market status filter ("open", "closed", etc.)

        Returns:
            List of MarketPrice objects
        """
        should_close = False
        if client is None:
            client = httpx.AsyncClient()
            should_close = True

        try:
            markets = []
            params: dict[str, Any] = {"status": status, "limit": 200}

            # Kalshi uses series tickers to group related markets
            series_list = KALSHI_SPORT_SERIES.get(sport, []) if sport else []
            if not series_list:
                # Fetch all sports markets
                for s in KALSHI_SPORT_SERIES.values():
                    series_list.extend(s)

            for series_ticker in series_list:
                params["series_ticker"] = series_ticker
                try:
                    resp = await client.get(
                        f"{KALSHI_BASE}/markets",
                        params=params,
                        timeout=15.0,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    for m in data.get("markets", []):
                        yes_price = m.get("yes_price", 0)
                        # Kalshi prices are in cents (1-99)
                        if isinstance(yes_price, (int, float)) and yes_price > 1:
                            yes_price = yes_price / 100.0

                        markets.append(MarketPrice(
                            game_id=None,  # Will be matched later
                            platform=Platform.KALSHI,
                            market_id=m.get("ticker", ""),
                            market_type=self._classify_market(m.get("title", "")),
                            contract_title=m.get("title", ""),
                            yes_price=yes_price,
                            volume=float(m.get("volume", 0)),
                        ))
                except httpx.HTTPError as e:
                    logger.warning("Kalshi fetch error", series=series_ticker, error=str(e))

            logger.info("Kalshi markets fetched", count=len(markets))
            return markets
        finally:
            if should_close:
                await client.aclose()

    def _classify_market(self, title: str) -> MarketType:
        title_lower = title.lower()
        if "win" in title_lower and ("season" in title_lower or "regular" in title_lower):
            return MarketType.SEASON_WIN_TOTAL
        if "division" in title_lower:
            return MarketType.DIVISION_WINNER
        if "conference" in title_lower or "afc" in title_lower or "nfc" in title_lower:
            return MarketType.CONFERENCE_WINNER
        if "super bowl" in title_lower or "championship" in title_lower or "world series" in title_lower:
            return MarketType.CHAMPION
        if "over" in title_lower or "under" in title_lower or "total" in title_lower:
            return MarketType.TOTAL
        if "spread" in title_lower or "by" in title_lower:
            return MarketType.SPREAD
        return MarketType.MONEYLINE


class PolymarketPriceCollector:
    """Fetch sports contract prices from Polymarket Gamma API."""

    async def fetch_markets(
        self,
        sport: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> list[MarketPrice]:
        """Fetch active sports markets from Polymarket.

        Uses the Gamma API to find events tagged with sports categories.
        """
        should_close = False
        if client is None:
            client = httpx.AsyncClient()
            should_close = True

        try:
            params: dict[str, Any] = {
                "active": True,
                "closed": False,
                "limit": 100,
                "order": "startTime",
                "ascending": True,
            }

            # Polymarket uses tags for sports
            sport_tags = {
                "nfl": "nfl",
                "nba": "nba",
                "mlb": "mlb",
            }
            tag = sport_tags.get(sport, "sports") if sport else "sports"
            params["tag"] = tag

            try:
                resp = await client.get(
                    f"{POLYMARKET_GAMMA_BASE}/events",
                    params=params,
                    timeout=15.0,
                )
                resp.raise_for_status()
                events = resp.json()
            except httpx.HTTPError as e:
                logger.error("Polymarket Gamma API error", error=str(e))
                return []

            markets = []
            for event in events:
                for market in event.get("markets", []):
                    outcome_prices = market.get("outcomePrices", "")
                    # Parse outcome prices (JSON string of array)
                    yes_price = 0.5
                    if isinstance(outcome_prices, str) and outcome_prices:
                        try:
                            import json
                            prices = json.loads(outcome_prices)
                            if prices:
                                yes_price = float(prices[0])
                        except (json.JSONDecodeError, IndexError, ValueError):
                            pass
                    elif isinstance(outcome_prices, list) and outcome_prices:
                        yes_price = float(outcome_prices[0])

                    markets.append(MarketPrice(
                        game_id=None,
                        platform=Platform.POLYMARKET,
                        market_id=str(market.get("id", "")),
                        market_type=MarketType.MONEYLINE,  # Will refine later
                        contract_title=market.get("question", ""),
                        yes_price=yes_price,
                        volume=float(market.get("volume", 0)),
                    ))

            logger.info("Polymarket markets fetched", count=len(markets))
            return markets
        finally:
            if should_close:
                await client.aclose()
