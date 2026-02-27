"""NFL EPA-based efficiency metrics and DVOA-style opponent adjustment.

The core idea: Expected Points Added (EPA) per play measures how much each play
changes the expected score. Unlike yards, EPA accounts for game situation
(down, distance, field position, score) making it the gold standard for
measuring offensive and defensive efficiency.

Opponent adjustment uses ridge regression: we regress each team's EPA on
dummy variables for offense and defense, with L2 penalty to handle
multicollinearity (every play has exactly one offense and one defense).
This is the same approach Football Outsiders uses for DVOA.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from core.types import FeatureDict, TeamAbbr
from features.base import BaseFeatureEngine


class NFLEfficiencyEngine(BaseFeatureEngine):
    sport = "nfl"

    def __init__(self, pbp: pd.DataFrame | None = None):
        self._pbp = pbp
        self._team_cache: dict[str, FeatureDict] = {}

    def set_pbp(self, pbp: pd.DataFrame) -> None:
        self._pbp = pbp
        self._team_cache.clear()

    def compute_features(self, team: TeamAbbr, season: Any, **kwargs: Any) -> FeatureDict:
        """Compute EPA-based efficiency features for one team.

        kwargs:
            through_week: Only include data through this week (inclusive).
            rolling_weeks: Number of recent weeks to use (default: all).
        """
        if self._pbp is None:
            raise ValueError("Play-by-play data not loaded. Call set_pbp() first.")

        through_week = kwargs.get("through_week")
        rolling_weeks = kwargs.get("rolling_weeks")

        cache_key = f"{team}_{season}_{through_week}_{rolling_weeks}"
        if cache_key in self._team_cache:
            return self._team_cache[cache_key]

        pbp = self._filter_plays(season, through_week, rolling_weeks)
        features = self._compute_team_epa(pbp, team)
        self._team_cache[cache_key] = features
        return features

    def compute_matchup_features(
        self, home_team: TeamAbbr, away_team: TeamAbbr, season: Any, **kwargs: Any
    ) -> FeatureDict:
        """Compute combined matchup features for a game."""
        home_f = self.compute_features(home_team, season, **kwargs)
        away_f = self.compute_features(away_team, season, **kwargs)

        matchup: FeatureDict = {}
        for key in home_f:
            matchup[f"home_{key}"] = home_f[key]
        for key in away_f:
            matchup[f"away_{key}"] = away_f[key]

        # Differential features (home advantage implicit)
        matchup["epa_diff"] = home_f.get("off_epa_per_play", 0) - away_f.get("off_epa_per_play", 0)
        matchup["def_epa_diff"] = home_f.get("def_epa_per_play", 0) - away_f.get("def_epa_per_play", 0)
        matchup["success_rate_diff"] = home_f.get("success_rate", 0) - away_f.get("success_rate", 0)

        return matchup

    def compute_all_teams(self, season: int, **kwargs: Any) -> dict[TeamAbbr, FeatureDict]:
        """Compute features for every team in a season."""
        if self._pbp is None:
            raise ValueError("Play-by-play data not loaded.")

        through_week = kwargs.get("through_week")
        pbp = self._filter_plays(season, through_week, kwargs.get("rolling_weeks"))

        teams = set(pbp["posteam"].dropna().unique()) | set(pbp["defteam"].dropna().unique())
        return {t: self._compute_team_epa(pbp, t) for t in teams if isinstance(t, str) and t}

    def compute_adjusted_efficiency(
        self, season: int, through_week: int | None = None, alpha: float = 1.0
    ) -> dict[TeamAbbr, FeatureDict]:
        """Ridge-regression opponent-adjusted efficiency (DVOA-style).

        For each play, EPA = offense_effect + defense_effect + error.
        Ridge regression (L2 penalty alpha) estimates each team's true
        offensive and defensive contribution net of opponent quality.

        Args:
            season: NFL season year.
            through_week: Include games through this week.
            alpha: Ridge regression penalty (higher = more regression to mean).

        Returns:
            Dict of {team: {adj_off_epa, adj_def_epa, adj_net_epa}}
        """
        if self._pbp is None:
            raise ValueError("Play-by-play data not loaded.")

        pbp = self._filter_plays(season, through_week)
        if pbp.empty:
            return {}

        teams = sorted(set(pbp["posteam"].dropna().unique()) | set(pbp["defteam"].dropna().unique()))
        teams = [t for t in teams if isinstance(t, str) and t]
        if not teams:
            return {}

        team_idx = {t: i for i, t in enumerate(teams)}
        n_teams = len(teams)
        n_plays = len(pbp)

        # Build design matrix: [off_team_dummies | def_team_dummies]
        X = np.zeros((n_plays, 2 * n_teams), dtype=np.float32)
        y = pbp["epa"].values.astype(np.float32)

        for i, (_, row) in enumerate(pbp.iterrows()):
            off = row.get("posteam")
            def_ = row.get("defteam")
            if off in team_idx:
                X[i, team_idx[off]] = 1.0  # Offensive dummy
            if def_ in team_idx:
                X[i, n_teams + team_idx[def_]] = 1.0  # Defensive dummy

        # Ridge regression: (X'X + αI)^{-1} X'y
        XtX = X.T @ X
        Xty = X.T @ y
        reg = alpha * np.eye(2 * n_teams, dtype=np.float32)
        coeffs = np.linalg.solve(XtX + reg, Xty)

        off_coeffs = coeffs[:n_teams]
        def_coeffs = coeffs[n_teams:]

        result: dict[TeamAbbr, FeatureDict] = {}
        for team, idx in team_idx.items():
            result[team] = {
                "adj_off_epa": float(off_coeffs[idx]),
                "adj_def_epa": float(def_coeffs[idx]),
                "adj_net_epa": float(off_coeffs[idx] - def_coeffs[idx]),
            }

        return result

    # ── Private helpers ──────────────────────────────────────

    def _filter_plays(
        self, season: int, through_week: int | None = None, rolling_weeks: int | None = None
    ) -> pd.DataFrame:
        """Filter PBP to real plays (pass/run with EPA) within season/week bounds."""
        pbp = self._pbp
        mask = (
            (pbp["season"] == season)
            & (pbp["season_type"] == "REG")
            & (pbp["play_type"].isin(["pass", "run"]))
            & (pbp["epa"].notna())
        )

        if through_week is not None:
            mask &= pbp["week"] <= through_week
            if rolling_weeks is not None:
                start_week = max(1, through_week - rolling_weeks + 1)
                mask &= pbp["week"] >= start_week

        return pbp.loc[mask].copy()

    def _compute_team_epa(self, pbp: pd.DataFrame, team: str) -> FeatureDict:
        """Compute raw EPA metrics for a single team."""
        # Offensive plays
        off = pbp[pbp["posteam"] == team]
        # Defensive plays
        def_ = pbp[pbp["defteam"] == team]

        off_epa = off["epa"].mean() if len(off) > 0 else 0.0
        def_epa = def_["epa"].mean() if len(def_) > 0 else 0.0

        # Pass vs rush splits
        off_pass = off[off["play_type"] == "pass"]
        off_rush = off[off["play_type"] == "run"]

        pass_epa = off_pass["epa"].mean() if len(off_pass) > 0 else 0.0
        rush_epa = off_rush["epa"].mean() if len(off_rush) > 0 else 0.0

        # Success rate (% of plays with EPA > 0)
        success_rate = (off["epa"] > 0).mean() if len(off) > 0 else 0.5

        # Explosive play rate (20+ yard gains)
        if "yards_gained" in off.columns and len(off) > 0:
            explosive_rate = (off["yards_gained"] >= 20).mean()
        else:
            explosive_rate = 0.0

        # Turnover rate
        if "interception" in off.columns and "fumble_lost" in off.columns and len(off) > 0:
            turnovers = off["interception"].fillna(0).sum() + off["fumble_lost"].fillna(0).sum()
            turnover_rate = turnovers / len(off)
        else:
            turnover_rate = 0.0

        # Red zone (inside opponent's 20)
        if "yardline_100" in off.columns:
            rz = off[off["yardline_100"] <= 20]
            rz_td_rate = rz["touchdown"].mean() if len(rz) > 0 and "touchdown" in rz.columns else 0.0
        else:
            rz_td_rate = 0.0

        # Defensive success rate
        def_success_rate = (def_["epa"] < 0).mean() if len(def_) > 0 else 0.5

        return {
            "off_epa_per_play": float(off_epa),
            "def_epa_per_play": float(def_epa),
            "net_epa_per_play": float(off_epa - def_epa),
            "pass_epa": float(pass_epa),
            "rush_epa": float(rush_epa),
            "success_rate": float(success_rate),
            "def_success_rate": float(def_success_rate),
            "explosive_play_rate": float(explosive_rate),
            "turnover_rate": float(turnover_rate),
            "red_zone_td_rate": float(rz_td_rate),
            "off_plays": len(off),
            "def_plays": len(def_),
            "pass_rate": len(off_pass) / len(off) if len(off) > 0 else 0.5,
        }
