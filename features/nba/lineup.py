"""NBA lineup-level features for net rating analysis."""

from __future__ import annotations

import pandas as pd

from core.types import FeatureDict, TeamAbbr


def compute_lineup_features(
    team: TeamAbbr,
    lineup_df: pd.DataFrame,
    min_minutes: float = 50.0,
) -> FeatureDict:
    """Compute lineup-level features from 5-man combo data.

    Args:
        team: Team abbreviation.
        lineup_df: DataFrame from NBALineupCollector.
        min_minutes: Minimum minutes for a lineup to be included.

    Returns:
        Features about lineup depth, best lineup net rating, and lineup volatility.
    """
    if lineup_df.empty:
        return _default()

    team_lineups = lineup_df[lineup_df["TEAM_ABBREVIATION"] == team].copy()
    if team_lineups.empty:
        return _default()

    # Filter by minimum minutes
    if "MIN" in team_lineups.columns:
        team_lineups = team_lineups[team_lineups["MIN"] >= min_minutes]

    if team_lineups.empty:
        return _default()

    net_ratings = team_lineups["NET_RATING"].values if "NET_RATING" in team_lineups.columns else []
    if len(net_ratings) == 0:
        return _default()

    return {
        "best_lineup_net_rtg": float(max(net_ratings)),
        "worst_lineup_net_rtg": float(min(net_ratings)),
        "lineup_net_rtg_std": float(pd.Series(net_ratings).std()) if len(net_ratings) > 1 else 0.0,
        "num_quality_lineups": float(sum(1 for r in net_ratings if r > 0)),
        "lineup_depth": float(len(net_ratings)),
    }


def _default() -> FeatureDict:
    return {
        "best_lineup_net_rtg": 0.0,
        "worst_lineup_net_rtg": 0.0,
        "lineup_net_rtg_std": 0.0,
        "num_quality_lineups": 0.0,
        "lineup_depth": 0.0,
    }
