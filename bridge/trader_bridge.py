"""Bridge between sports prediction models and the trading infrastructure.

Converts our sports Edge objects into prediction_market_trader Signal objects,
enabling the existing Kelly sizing, risk management, and execution engines
to handle sports predictions alongside other market strategies.

The prediction_market_trader system expects:
- Signal with model_probability, market_price, edge, confidence
- These feed into Kelly sizing (sizing/kelly.py)
- Then risk checks (risk/risk_manager.py)
- Then execution (execution/paper_engine.py or live_engine.py)
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import structlog

from core.models import Edge

logger = structlog.get_logger()

# Add prediction_market_trader to path for imports
_TRADER_PATH = Path(__file__).resolve().parent.parent.parent / "prediction_market_trader"


def _import_trader_models():
    """Lazy import of prediction_market_trader models."""
    if str(_TRADER_PATH) not in sys.path:
        sys.path.insert(0, str(_TRADER_PATH))

    from core.models import Platform as TraderPlatform
    from core.models import Side, Signal, TradeAction

    return TraderPlatform, Side, Signal, TradeAction


def edge_to_signal(edge: Edge) -> object:
    """Convert a sports Edge into a prediction_market_trader Signal.

    This bridges our sports models into the existing trading infrastructure:
    - Kelly sizing via prediction_market_trader/sizing/kelly.py
    - Risk management via prediction_market_trader/risk/risk_manager.py
    - Execution via prediction_market_trader/execution/

    Args:
        edge: An Edge from our sports prediction system.

    Returns:
        A prediction_market_trader Signal object.
    """
    TraderPlatform, Side, Signal, TradeAction = _import_trader_models()

    # Map our platform enum to trader's enum
    platform_map = {
        "kalshi": TraderPlatform.KALSHI,
        "polymarket": TraderPlatform.POLYMARKET,
    }
    platform_str = edge.market_price.platform.value
    trader_platform = platform_map.get(platform_str, TraderPlatform.KALSHI)

    # Determine side and action
    # Positive edge = model thinks YES is underpriced → BUY YES
    # Negative edge = model thinks YES is overpriced → BUY NO (or SELL YES)
    if edge.edge > 0:
        side = Side.YES
        action = TradeAction.BUY
        model_prob = Decimal(str(edge.model_prob))
        market_price = Decimal(str(edge.market_prob))
    else:
        side = Side.NO
        action = TradeAction.BUY
        model_prob = Decimal(str(1.0 - edge.model_prob))
        market_price = Decimal(str(1.0 - edge.market_prob))

    edge_decimal = model_prob - market_price

    return Signal(
        strategy_name=f"sports_{edge.sport.value}_{edge.prediction.model_name}",
        canonical_id=f"sports_{edge.prediction.game_id}",
        platform=trader_platform,
        platform_market_id=edge.market_price.market_id,
        side=side,
        model_probability=model_prob,
        market_price=market_price,
        edge=edge_decimal,
        confidence=edge.prediction.confidence,
        recommended_action=action,
        raw_metadata={
            "sport": edge.sport.value,
            "game_id": edge.prediction.game_id,
            "model_name": edge.prediction.model_name,
            "edge_type": edge.edge_type.value,
            "home_win_prob": edge.prediction.home_win_prob,
            "away_win_prob": edge.prediction.away_win_prob,
            "contract_title": edge.market_price.contract_title,
        },
    )


def edges_to_signals(edges: list[Edge]) -> list:
    """Convert multiple edges to signals, logging any failures."""
    signals = []
    for edge in edges:
        try:
            signal = edge_to_signal(edge)
            signals.append(signal)
        except Exception as e:
            logger.warning("Failed to convert edge to signal",
                          game_id=edge.prediction.game_id, error=str(e))
    return signals
