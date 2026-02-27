"""Edge detection: compare model predictions against market prices.

The core value proposition of the system. For each game where we have:
1. A calibrated model probability
2. A market price (Kalshi, Polymarket, or Vegas)

We compute edge = model_prob - market_prob. Positive edge means
the market is underpricing an outcome relative to our model.

Signals are generated when |edge| exceeds a sport-specific threshold.
"""

from __future__ import annotations

from datetime import datetime, timezone

import structlog

from config.settings import settings
from core.enums import EdgeType, Platform, Sport
from core.models import Edge, MarketPrice, Prediction, VegasLine
from core.types import Probability

logger = structlog.get_logger()

MIN_EDGE_BY_SPORT = {
    "nfl": settings.nfl_min_edge,
    "nba": settings.nba_min_edge,
    "mlb": settings.mlb_min_edge,
}


class EdgeScanner:
    """Scan for edges between model predictions and market prices."""

    def scan(
        self,
        predictions: list[Prediction],
        market_prices: list[MarketPrice],
        vegas_lines: list[VegasLine] | None = None,
    ) -> list[Edge]:
        """Compare all predictions against market prices and identify edges.

        Args:
            predictions: Model-generated predictions with game_ids.
            market_prices: Current market prices with game_ids.
            vegas_lines: Optional Vegas lines for reference/comparison.

        Returns:
            List of Edge objects where |edge| > min threshold.
        """
        # Index predictions and lines by game_id
        pred_by_game: dict[str, Prediction] = {}
        for p in predictions:
            pred_by_game[p.game_id] = p

        vegas_by_game: dict[str, VegasLine] = {}
        if vegas_lines:
            for vl in vegas_lines:
                vegas_by_game[vl.game_id] = vl

        edges: list[Edge] = []

        for mp in market_prices:
            if mp.game_id is None or mp.game_id not in pred_by_game:
                continue

            pred = pred_by_game[mp.game_id]
            sport = pred.sport.value if hasattr(pred.sport, "value") else str(pred.sport)
            min_edge = MIN_EDGE_BY_SPORT.get(sport, 0.05)

            # Compare home team win probability
            model_prob = pred.home_win_prob
            market_prob = mp.yes_price  # Assuming YES = home team wins

            edge_value = model_prob - market_prob

            if abs(edge_value) >= min_edge:
                vl = vegas_by_game.get(mp.game_id)

                edge = Edge(
                    prediction=pred,
                    market_price=mp,
                    model_prob=model_prob,
                    market_prob=market_prob,
                    edge=edge_value,
                    edge_type=self._classify_edge_type(mp),
                    sport=pred.sport,
                    vegas_line=vl,
                    metadata={
                        "model_name": pred.model_name,
                        "platform": mp.platform.value,
                        "confidence": pred.confidence,
                        "contract": mp.contract_title,
                    },
                )
                edges.append(edge)

                logger.info(
                    "Edge detected",
                    game=mp.game_id,
                    sport=sport,
                    model=f"{model_prob:.3f}",
                    market=f"{market_prob:.3f}",
                    edge=f"{edge_value:+.3f}",
                    platform=mp.platform.value,
                )

        # Sort by absolute edge descending (best edges first)
        edges.sort(key=lambda e: abs(e.edge), reverse=True)

        logger.info("Edge scan complete", predictions=len(predictions),
                    markets=len(market_prices), edges_found=len(edges))

        return edges

    def scan_totals(
        self,
        game_id: str,
        predicted_total: float,
        market_total_line: float,
        predicted_std: float = 14.0,
        sport: str = "nfl",
    ) -> Edge | None:
        """Detect edge on total (over/under) markets.

        Compares our projected total vs the market line.
        """
        import math

        min_edge = MIN_EDGE_BY_SPORT.get(sport, 0.05)

        # P(over) using normal distribution
        z = (predicted_total - market_total_line) / predicted_std
        over_prob = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

        # Market prices overs at ~0.50 (minus vig)
        market_over_prob = 0.50
        edge_value = over_prob - market_over_prob

        if abs(edge_value) >= min_edge:
            return Edge(
                prediction=Prediction(
                    game_id=game_id, sport=Sport(sport), model_name="totals",
                    home_win_prob=0.5, away_win_prob=0.5,
                    predicted_total=predicted_total,
                ),
                market_price=MarketPrice(
                    game_id=game_id, platform=Platform.KALSHI,
                    market_id="", market_type="total",
                    contract_title=f"Total Over {market_total_line}",
                    yes_price=market_over_prob,
                ),
                model_prob=over_prob,
                market_prob=market_over_prob,
                edge=edge_value,
                edge_type=EdgeType.TOTAL,
                sport=Sport(sport),
            )

        return None

    def _classify_edge_type(self, mp: MarketPrice) -> EdgeType:
        """Classify an edge by market type."""
        mt = mp.market_type
        if hasattr(mt, "value"):
            mt = mt.value
        mt_str = str(mt).lower()
        if "total" in mt_str:
            return EdgeType.TOTAL
        if "prop" in mt_str:
            return EdgeType.PROP
        if "season" in mt_str or "win_total" in mt_str:
            return EdgeType.SEASON
        return EdgeType.GAME
