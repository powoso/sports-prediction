"""Structural market inefficiency detection.

Prediction markets have documented biases:
1. Favorite-longshot bias: Favorites are underpriced, longshots overpriced
2. Overs bias: Public bettors prefer overs (more exciting)
3. Home team bias: Public overvalues home teams slightly
4. Recency bias: Recent performance is overweighted vs long-term fundamentals
5. Star player bias: Markets overprice teams with famous players

These biases create systematic edges that persist because:
- Prediction market participants are less sophisticated than Vegas sharps
- Thin liquidity means prices don't always reflect true probabilities
- Market structure (Kalshi binary contracts) creates pricing anomalies
"""

from __future__ import annotations

from dataclasses import dataclass

from core.models import Edge, Prediction, VegasLine
from core.types import Probability


@dataclass
class InefficiencyFlag:
    """A detected structural inefficiency."""
    type: str
    description: str
    estimated_edge: float
    confidence: float


def detect_favorite_longshot_bias(
    edges: list[Edge],
) -> list[InefficiencyFlag]:
    """Detect if prediction markets show favorite-longshot bias.

    In efficient markets, the average edge should be ~0 across all probability buckets.
    If we see positive edges (model > market) for favorites and negative for longshots,
    that's the classic bias.
    """
    flags: list[InefficiencyFlag] = []

    # Bucket edges by market probability
    fav_edges = [e for e in edges if e.market_prob > 0.60]
    longshot_edges = [e for e in edges if e.market_prob < 0.30]

    if len(fav_edges) >= 5:
        avg_fav_edge = sum(e.edge for e in fav_edges) / len(fav_edges)
        if avg_fav_edge > 0.02:
            flags.append(InefficiencyFlag(
                type="favorite_longshot_bias",
                description=f"Favorites underpriced by avg {avg_fav_edge:.1%} ({len(fav_edges)} markets)",
                estimated_edge=avg_fav_edge,
                confidence=min(0.9, len(fav_edges) / 20.0),
            ))

    if len(longshot_edges) >= 5:
        avg_long_edge = sum(e.edge for e in longshot_edges) / len(longshot_edges)
        if avg_long_edge < -0.02:
            flags.append(InefficiencyFlag(
                type="favorite_longshot_bias",
                description=f"Longshots overpriced by avg {abs(avg_long_edge):.1%} ({len(longshot_edges)} markets)",
                estimated_edge=avg_long_edge,
                confidence=min(0.9, len(longshot_edges) / 20.0),
            ))

    return flags


def detect_platform_divergence(
    edges: list[Edge],
    divergence_threshold: float = 0.05,
) -> list[InefficiencyFlag]:
    """Detect where Kalshi and Polymarket prices diverge significantly.

    When the same event is priced differently on two platforms,
    it creates arbitrage-like opportunities.
    """
    flags: list[InefficiencyFlag] = []

    # Group edges by game_id
    by_game: dict[str, list[Edge]] = {}
    for e in edges:
        gid = e.prediction.game_id
        by_game.setdefault(gid, []).append(e)

    for gid, game_edges in by_game.items():
        platforms = set(e.market_price.platform.value for e in game_edges)
        if len(platforms) < 2:
            continue

        # Find price divergence between platforms
        by_platform = {}
        for e in game_edges:
            by_platform[e.market_price.platform.value] = e.market_prob

        prices = list(by_platform.values())
        if len(prices) >= 2:
            divergence = max(prices) - min(prices)
            if divergence >= divergence_threshold:
                flags.append(InefficiencyFlag(
                    type="platform_divergence",
                    description=f"Game {gid}: {divergence:.1%} price gap across platforms",
                    estimated_edge=divergence / 2.0,
                    confidence=0.7,
                ))

    return flags


def detect_vegas_prediction_market_lag(
    prediction: Prediction,
    vegas_line: VegasLine,
    market_prob: Probability,
) -> InefficiencyFlag | None:
    """Detect when prediction markets haven't caught up to Vegas line moves.

    Vegas lines are moved by sharp bettors. If Vegas implies P=0.65 but
    Kalshi still prices at 0.58, the prediction market is lagging.
    """
    vegas_prob = vegas_line.implied_home_prob
    if vegas_prob is None:
        return None

    lag = vegas_prob - market_prob
    if abs(lag) >= 0.05:
        return InefficiencyFlag(
            type="vegas_lag",
            description=f"Vegas implies {vegas_prob:.1%} but market at {market_prob:.1%} ({lag:+.1%} lag)",
            estimated_edge=lag,
            confidence=0.8,
        )

    return None
