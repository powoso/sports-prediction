"""MLB batting features: xwOBA, barrel rates, exit velocity, platoon splits.

xwOBA (expected weighted on-base average) is the batting equivalent of EPA:
it measures offensive production based on the quality of contact
(exit velocity + launch angle) rather than outcomes, removing defense
and luck from the equation.

Barrel rate (exit velo >= 98 mph, launch angle 26-30 degrees) is the
best single predictor of power production.
"""

from __future__ import annotations

import pandas as pd

from core.types import FeatureDict, TeamAbbr


class MLBBattingEngine:
    """Compute Statcast-based batting features."""

    def __init__(self, statcast: pd.DataFrame | None = None, team_batting: pd.DataFrame | None = None):
        self._statcast = statcast
        self._team_batting = team_batting

    def set_data(self, statcast: pd.DataFrame = None, team_batting: pd.DataFrame = None) -> None:
        if statcast is not None:
            self._statcast = statcast
        if team_batting is not None:
            self._team_batting = team_batting

    def compute_features(self, team: TeamAbbr, **kwargs) -> FeatureDict:
        """Compute batting features from Statcast and FanGraphs data."""
        features: FeatureDict = {}

        # From FanGraphs team batting (334 columns)
        if self._team_batting is not None and not self._team_batting.empty:
            row = self._team_batting[self._team_batting["Team"].str.contains(team, case=False, na=False)]
            if not row.empty:
                row = row.iloc[0]
                features.update({
                    "woba": float(row.get("wOBA", 0.320)),
                    "wrc_plus": float(row.get("wRC+", 100)),
                    "iso": float(row.get("ISO", 0.150)),
                    "babip": float(row.get("BABIP", 0.300)),
                    "k_pct": float(row.get("K%", 0.22)) if isinstance(row.get("K%"), (int, float)) else 0.22,
                    "bb_pct": float(row.get("BB%", 0.08)) if isinstance(row.get("BB%"), (int, float)) else 0.08,
                    "hr_fb_ratio": float(row.get("HR/FB", 0.12)) if isinstance(row.get("HR/FB"), (int, float)) else 0.12,
                })

        # From Statcast (batted ball quality)
        if self._statcast is not None and not self._statcast.empty:
            team_batted = self._statcast[
                (self._statcast["home_team"] == team) | (self._statcast["away_team"] == team)
            ]
            # Filter to batted balls (in play)
            batted = team_batted[team_batted["type"] == "X"]  # X = in play

            if len(batted) > 0:
                # Exit velocity
                ev = batted["launch_speed"].dropna()
                features["avg_exit_velo"] = float(ev.mean()) if len(ev) > 0 else 88.0
                features["max_exit_velo"] = float(ev.max()) if len(ev) > 0 else 110.0
                features["hard_hit_pct"] = float((ev >= 95).mean()) if len(ev) > 0 else 0.35

                # Launch angle
                la = batted["launch_angle"].dropna()
                features["avg_launch_angle"] = float(la.mean()) if len(la) > 0 else 12.0

                # Barrel rate
                if "launch_speed" in batted.columns and "launch_angle" in batted.columns:
                    both = batted.dropna(subset=["launch_speed", "launch_angle"])
                    barrels = both[
                        (both["launch_speed"] >= 98) &
                        (both["launch_angle"] >= 26) &
                        (both["launch_angle"] <= 30)
                    ]
                    features["barrel_pct"] = len(barrels) / len(both) if len(both) > 0 else 0.06

                # Expected metrics
                xwoba = batted["estimated_woba_using_speedangle"].dropna()
                features["xwoba"] = float(xwoba.mean()) if len(xwoba) > 0 else 0.320

                xba = batted["estimated_ba_using_speedangle"].dropna()
                features["xba"] = float(xba.mean()) if len(xba) > 0 else 0.250

        # Defaults for missing values
        defaults = {
            "woba": 0.320, "wrc_plus": 100, "iso": 0.150, "babip": 0.300,
            "k_pct": 0.22, "bb_pct": 0.08, "hr_fb_ratio": 0.12,
            "avg_exit_velo": 88.0, "max_exit_velo": 110.0, "hard_hit_pct": 0.35,
            "avg_launch_angle": 12.0, "barrel_pct": 0.06, "xwoba": 0.320, "xba": 0.250,
        }
        for k, v in defaults.items():
            features.setdefault(k, v)

        return features
