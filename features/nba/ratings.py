"""NBA net rating and Four Factors feature engine.

Net Rating (OffRtg - DefRtg per 100 possessions) is the NBA's EPA equivalent:
the single best measure of team quality. Dean Oliver's Four Factors explain
~95% of variance in net rating:

1. Effective FG% (shooting efficiency)
2. Turnover % (ball security)
3. Offensive Rebound % (second chances)
4. Free Throw Rate (getting to the line)

Opponent-adjusted ratings use iterative regression (same concept as NFL DVOA):
raw ratings are adjusted by the quality of opponents faced.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.types import FeatureDict, TeamAbbr
from features.base import BaseFeatureEngine


class NBARatingsEngine(BaseFeatureEngine):
    """Compute NBA offensive/defensive/net ratings and Four Factors."""

    sport = "nba"

    def __init__(self, advanced_stats: pd.DataFrame | None = None):
        self._stats = advanced_stats
        self._per_game_ratings: dict[TeamAbbr, list[dict]] = {}  # For opponent adjustment

    def set_stats(self, df: pd.DataFrame) -> None:
        """Load league-wide advanced stats DataFrame from NBAAdvancedStatsCollector."""
        self._stats = df

    def set_game_ratings(self, ratings: dict[TeamAbbr, list[dict]]) -> None:
        """Load per-game ratings for opponent adjustment.

        Each entry: {"game_id": str, "opponent": str, "off_rating": float, "def_rating": float, ...}
        """
        self._per_game_ratings = ratings

    def compute_features(self, team: TeamAbbr, season: Any, **kwargs: Any) -> FeatureDict:
        """Compute team ratings from season-level advanced stats."""
        if self._stats is None or self._stats.empty:
            return self._default_features()

        row = self._stats[self._stats["TEAM_ABBREVIATION"] == team]
        if row.empty:
            return self._default_features()
        row = row.iloc[0]

        return {
            "off_rating": float(row.get("OFF_RATING", 112.0)),
            "def_rating": float(row.get("DEF_RATING", 112.0)),
            "net_rating": float(row.get("NET_RATING", 0.0)),
            "pace": float(row.get("PACE", 100.0)),
            # Four Factors (offense)
            "efg_pct": float(row.get("EFG_PCT", 0.50)),
            "tov_pct": float(row.get("TM_TOV_PCT", 14.0)),
            "orb_pct": float(row.get("OREB_PCT", 25.0)),
            "ft_rate": float(row.get("FTA_RATE", 0.25)),
            # Four Factors (defense / opponent)
            "opp_efg_pct": float(row.get("OPP_EFG_PCT", 0.50)),
            "opp_tov_pct": float(row.get("OPP_TOV_PCT", 14.0)),
            "opp_orb_pct": float(row.get("OPP_OREB_PCT", 25.0)),
            "opp_ft_rate": float(row.get("OPP_FTA_RATE", 0.25)),
            # Record
            "wins": float(row.get("W", 0)),
            "losses": float(row.get("L", 0)),
            "win_pct": float(row.get("W_PCT", 0.50)),
            "games_played": float(row.get("GP", 0)),
        }

    def compute_matchup_features(
        self, home_team: TeamAbbr, away_team: TeamAbbr, season: Any, **kwargs: Any
    ) -> FeatureDict:
        """Compute matchup features for an NBA game."""
        home_f = self.compute_features(home_team, season, **kwargs)
        away_f = self.compute_features(away_team, season, **kwargs)

        matchup: FeatureDict = {}
        for k, v in home_f.items():
            matchup[f"home_{k}"] = v
        for k, v in away_f.items():
            matchup[f"away_{k}"] = v

        # Key differentials
        matchup["net_rating_diff"] = home_f["net_rating"] - away_f["net_rating"]
        matchup["pace_avg"] = (home_f["pace"] + away_f["pace"]) / 2.0
        matchup["efg_diff"] = home_f["efg_pct"] - away_f["opp_efg_pct"]

        return matchup

    def compute_adjusted_ratings(
        self, iterations: int = 5
    ) -> dict[TeamAbbr, FeatureDict]:
        """Opponent-adjusted net rating via iterative SOS.

        Similar to NFL DVOA adjustment: each team's ratings are adjusted
        by the quality of opponents they've faced.
        """
        if not self._per_game_ratings:
            # Fall back to raw ratings
            if self._stats is not None:
                teams = self._stats["TEAM_ABBREVIATION"].unique()
                return {t: self.compute_features(t, None) for t in teams}
            return {}

        # Initialize with raw averages
        teams = list(self._per_game_ratings.keys())
        strength: dict[TeamAbbr, float] = {}

        for team in teams:
            games = self._per_game_ratings.get(team, [])
            if games:
                net_ratings = [g["off_rating"] - g["def_rating"] for g in games]
                strength[team] = np.mean(net_ratings)
            else:
                strength[team] = 0.0

        # Iterative adjustment
        for _ in range(iterations):
            new_strength: dict[TeamAbbr, float] = {}
            for team in teams:
                games = self._per_game_ratings.get(team, [])
                if not games:
                    new_strength[team] = 0.0
                    continue

                adj_ratings = []
                for g in games:
                    opp = g.get("opponent", "")
                    opp_str = strength.get(opp, 0.0)
                    raw_net = g["off_rating"] - g["def_rating"]
                    # Adjust: if opponent was strong, our rating gets a boost
                    adj_ratings.append(raw_net + opp_str * 0.1)

                new_strength[team] = np.mean(adj_ratings) if adj_ratings else 0.0

            strength = new_strength

        # Convert to feature dicts
        result: dict[TeamAbbr, FeatureDict] = {}
        for team in teams:
            base = self.compute_features(team, None)
            base["adj_net_rating"] = strength.get(team, 0.0)
            result[team] = base

        return result

    def _default_features(self) -> FeatureDict:
        return {
            "off_rating": 112.0,
            "def_rating": 112.0,
            "net_rating": 0.0,
            "pace": 100.0,
            "efg_pct": 0.50,
            "tov_pct": 14.0,
            "orb_pct": 25.0,
            "ft_rate": 0.25,
            "opp_efg_pct": 0.50,
            "opp_tov_pct": 14.0,
            "opp_orb_pct": 25.0,
            "opp_ft_rate": 0.25,
            "wins": 0.0,
            "losses": 0.0,
            "win_pct": 0.50,
            "games_played": 0.0,
        }
