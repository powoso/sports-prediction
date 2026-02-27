"""MLB pitching features: spin rates, pitch mix, xERA, FIP.

FIP (Fielding Independent Pitching) isolates what a pitcher controls:
strikeouts, walks, hit-by-pitches, and home runs. It removes defense
and luck (BABIP regression), making it more predictive than ERA.

Stuff+ metrics from Statcast measure raw stuff quality:
- Higher spin rate on fastballs → more ride → more whiffs
- Higher spin rate on breaking balls → more break → more chases
"""

from __future__ import annotations

import pandas as pd

from core.types import FeatureDict, TeamAbbr


class MLBPitchingEngine:
    """Compute pitching features from Statcast and FanGraphs data."""

    def __init__(self, statcast: pd.DataFrame | None = None, team_pitching: pd.DataFrame | None = None):
        self._statcast = statcast
        self._team_pitching = team_pitching

    def set_data(self, statcast: pd.DataFrame = None, team_pitching: pd.DataFrame = None) -> None:
        if statcast is not None:
            self._statcast = statcast
        if team_pitching is not None:
            self._team_pitching = team_pitching

    def compute_features(self, team: TeamAbbr, **kwargs) -> FeatureDict:
        """Compute team pitching features."""
        features: FeatureDict = {}

        # From FanGraphs team pitching
        if self._team_pitching is not None and not self._team_pitching.empty:
            row = self._team_pitching[self._team_pitching["Team"].str.contains(team, case=False, na=False)]
            if not row.empty:
                row = row.iloc[0]
                features.update({
                    "era": float(row.get("ERA", 4.00)),
                    "fip": float(row.get("FIP", 4.00)),
                    "xfip": float(row.get("xFIP", 4.00)),
                    "whip": float(row.get("WHIP", 1.30)),
                    "k_per_9": float(row.get("K/9", 8.5)),
                    "bb_per_9": float(row.get("BB/9", 3.0)),
                    "hr_per_9": float(row.get("HR/9", 1.2)),
                    "k_bb_ratio": float(row.get("K/BB", 2.8)) if isinstance(row.get("K/BB"), (int, float)) else 2.8,
                })

        # From Statcast (pitch quality)
        if self._statcast is not None and not self._statcast.empty:
            # Team pitching = when they are on defense
            team_pitching = self._statcast[
                ((self._statcast["home_team"] == team) & (self._statcast["inning_topbot"] == "Top")) |
                ((self._statcast["away_team"] == team) & (self._statcast["inning_topbot"] == "Bot"))
            ]

            if len(team_pitching) > 0:
                # Average fastball velocity
                fb_types = ["FF", "SI", "FC"]  # 4-seam, sinker, cutter
                fastballs = team_pitching[team_pitching["pitch_type"].isin(fb_types)]
                if len(fastballs) > 0:
                    features["avg_fb_velo"] = float(fastballs["release_speed"].mean())

                # Average spin rate
                spin = team_pitching["release_spin_rate"].dropna()
                features["avg_spin_rate"] = float(spin.mean()) if len(spin) > 0 else 2200.0

                # Whiff rate (swinging strikes / total pitches)
                desc = team_pitching["description"]
                swinging_strikes = desc.isin(["swinging_strike", "swinging_strike_blocked"]).sum()
                features["whiff_rate"] = swinging_strikes / len(team_pitching) if len(team_pitching) > 0 else 0.10

                # Called strike rate
                called_strikes = (desc == "called_strike").sum()
                features["called_strike_rate"] = called_strikes / len(team_pitching) if len(team_pitching) > 0 else 0.15

                # Chase rate (swings at pitches outside zone)
                if "zone" in team_pitching.columns:
                    outside = team_pitching[team_pitching["zone"].isin([11, 12, 13, 14])]
                    swings_outside = outside["description"].isin([
                        "swinging_strike", "foul", "hit_into_play", "foul_tip"
                    ]).sum()
                    features["chase_rate"] = swings_outside / len(outside) if len(outside) > 0 else 0.28

        # Defaults
        defaults = {
            "era": 4.00, "fip": 4.00, "xfip": 4.00, "whip": 1.30,
            "k_per_9": 8.5, "bb_per_9": 3.0, "hr_per_9": 1.2, "k_bb_ratio": 2.8,
            "avg_fb_velo": 93.0, "avg_spin_rate": 2200.0, "whiff_rate": 0.10,
            "called_strike_rate": 0.15, "chase_rate": 0.28,
        }
        for k, v in defaults.items():
            features.setdefault(k, v)

        return features
