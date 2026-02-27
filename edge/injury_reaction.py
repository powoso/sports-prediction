"""Injury news reaction speed analysis.

Compares how quickly prediction markets reprice after injury announcements
vs how quickly Vegas moves. Prediction markets with thinner liquidity and
less sophisticated participants often lag by minutes to hours.

The edge: if a star player is ruled out and Vegas moves immediately but
Kalshi/Polymarket hasn't updated, there's a window to trade.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import structlog

logger = structlog.get_logger()


@dataclass
class InjuryImpactEstimate:
    """Estimated impact of an injury on game probability."""
    player_name: str
    team: str
    status: str  # "Out", "Doubtful", "Questionable"
    position: str
    estimated_prob_shift: float  # How much the win prob changes (negative = team weakened)
    confidence: float


# Rough injury impact estimates by position (NFL)
# These are approximations; a proper model would use player-specific WAR
NFL_POSITION_IMPACT = {
    "QB": -0.15,    # Starting QB out = ~15% win prob drop
    "LT": -0.03,
    "RT": -0.02,
    "WR": -0.03,
    "TE": -0.01,
    "RB": -0.01,
    "CB": -0.02,
    "EDGE": -0.03,
    "DT": -0.01,
    "LB": -0.01,
    "S": -0.01,
    "K": -0.02,     # Kicker matters in close games
}

NBA_POSITION_IMPACT = {
    "star": -0.12,  # All-Star level player
    "starter": -0.05,
    "rotation": -0.02,
    "bench": -0.01,
}


def estimate_injury_impact(
    player_name: str,
    team: str,
    position: str,
    status: str,
    sport: str = "nfl",
) -> InjuryImpactEstimate:
    """Estimate the probability impact of a player's injury status.

    Args:
        player_name: Player name
        team: Team abbreviation
        position: Player position
        status: Injury status ("Out", "Doubtful", "Questionable", "Probable")
        sport: Sport key
    """
    # Status multiplier
    status_mult = {"Out": 1.0, "Doubtful": 0.75, "Questionable": 0.4, "Probable": 0.1}
    mult = status_mult.get(status, 0.25)

    if sport == "nfl":
        base_impact = NFL_POSITION_IMPACT.get(position, -0.01)
    elif sport == "nba":
        # Would need player tier classification
        base_impact = NBA_POSITION_IMPACT.get("starter", -0.05)
    else:
        base_impact = -0.02

    estimated_shift = base_impact * mult

    return InjuryImpactEstimate(
        player_name=player_name,
        team=team,
        status=status,
        position=position,
        estimated_prob_shift=estimated_shift,
        confidence=0.6 if status in ("Out", "Doubtful") else 0.3,
    )


def detect_stale_market_price(
    injury: InjuryImpactEstimate,
    current_market_prob: float,
    pre_injury_market_prob: float | None,
    vegas_implied_prob: float | None,
) -> dict | None:
    """Detect if a market hasn't repriced after an injury.

    Returns signal info if the market appears stale.
    """
    if abs(injury.estimated_prob_shift) < 0.03:
        return None  # Injury too minor to matter

    # If we have Vegas to compare against
    if vegas_implied_prob is not None:
        vegas_shift = vegas_implied_prob - current_market_prob
        if abs(vegas_shift) >= 0.04:
            return {
                "type": "injury_stale_market",
                "player": injury.player_name,
                "team": injury.team,
                "status": injury.status,
                "market_prob": current_market_prob,
                "vegas_prob": vegas_implied_prob,
                "gap": vegas_shift,
                "estimated_true_shift": injury.estimated_prob_shift,
            }

    # If we have pre-injury price to compare
    if pre_injury_market_prob is not None:
        expected_new_prob = pre_injury_market_prob + injury.estimated_prob_shift
        actual_shift = current_market_prob - pre_injury_market_prob
        expected_vs_actual = abs(injury.estimated_prob_shift) - abs(actual_shift)

        if expected_vs_actual > 0.03:  # Market hasn't moved enough
            return {
                "type": "injury_underreaction",
                "player": injury.player_name,
                "team": injury.team,
                "expected_shift": injury.estimated_prob_shift,
                "actual_shift": actual_shift,
                "underreaction": expected_vs_actual,
            }

    return None
