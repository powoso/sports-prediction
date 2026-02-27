"""NBA fatigue and rest features.

Back-to-back games are the single largest situational factor in the NBA:
- Teams on B2B lose at ~4-5% higher rate
- Teams on B2B score ~2-3 fewer points
- The effect is amplified by travel (west coast to east coast B2B)
- Second night of B2B with travel > 1000 miles is the worst case

Rest advantage compounds: a well-rested team vs a B2B team
has a measurable ~5-7 point swing.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from core.models import Game
from core.types import FeatureDict, TeamAbbr
from data.stadiums import travel_distance, timezone_diff_hours


class NBAFatigueEngine:
    """Compute fatigue-related features for NBA games."""

    def compute_features(
        self,
        game: Game,
        home_recent_games: list[Game],
        away_recent_games: list[Game],
    ) -> FeatureDict:
        """Compute fatigue features for both teams.

        Args:
            game: The upcoming game.
            home_recent_games: Home team's recent games sorted by date (most recent first).
            away_recent_games: Away team's recent games sorted by date (most recent first).
        """
        home_rest = self._compute_rest_features(
            game.game_date, game.home_team, home_recent_games, is_home=True
        )
        away_rest = self._compute_rest_features(
            game.game_date, game.away_team, away_recent_games, is_home=False
        )

        features: FeatureDict = {}
        for k, v in home_rest.items():
            features[f"home_{k}"] = v
        for k, v in away_rest.items():
            features[f"away_{k}"] = v

        # Differentials
        features["rest_advantage"] = home_rest["rest_days"] - away_rest["rest_days"]
        features["b2b_mismatch"] = away_rest["is_b2b"] - home_rest["is_b2b"]
        features["travel_diff"] = away_rest["recent_travel_miles"] - home_rest["recent_travel_miles"]

        return features

    def _compute_rest_features(
        self,
        game_date: datetime,
        team: TeamAbbr,
        recent_games: list[Game],
        is_home: bool,
    ) -> FeatureDict:
        """Compute rest features for a single team."""
        if not recent_games:
            return {
                "rest_days": 3.0,
                "is_b2b": 0.0,
                "is_3_in_4": 0.0,
                "is_4_in_5": 0.0,
                "recent_travel_miles": 0.0,
                "games_last_7_days": 0.0,
                "games_last_14_days": 0.0,
            }

        # Sort by date descending (most recent first)
        sorted_games = sorted(recent_games, key=lambda g: g.game_date, reverse=True)

        # Rest days since last game
        last_game = sorted_games[0]
        rest_days = (game_date - last_game.game_date).days

        # Back-to-back (played yesterday)
        is_b2b = rest_days <= 1

        # 3 games in 4 days
        four_days_ago = game_date - timedelta(days=4)
        games_in_4 = sum(1 for g in sorted_games if g.game_date >= four_days_ago)
        is_3_in_4 = games_in_4 >= 3

        # 4 games in 5 days
        five_days_ago = game_date - timedelta(days=5)
        games_in_5 = sum(1 for g in sorted_games if g.game_date >= five_days_ago)
        is_4_in_5 = games_in_5 >= 4

        # Games in last 7 and 14 days
        seven_days_ago = game_date - timedelta(days=7)
        fourteen_days_ago = game_date - timedelta(days=14)
        games_7 = sum(1 for g in sorted_games if g.game_date >= seven_days_ago)
        games_14 = sum(1 for g in sorted_games if g.game_date >= fourteen_days_ago)

        # Recent travel (cumulative miles over last 3 games)
        travel_miles = 0.0
        recent_locs = sorted_games[:3]
        for i in range(len(recent_locs) - 1):
            g1 = recent_locs[i]
            g2 = recent_locs[i + 1]
            # Where were they? (home or away)
            loc1 = g1.home_team if g1.home_team == team else g1.home_team  # Always at home team's venue
            loc2 = g2.home_team if g2.home_team == team else g2.home_team
            travel_miles += travel_distance(loc1, loc2, "nba")

        return {
            "rest_days": float(rest_days),
            "is_b2b": 1.0 if is_b2b else 0.0,
            "is_3_in_4": 1.0 if is_3_in_4 else 0.0,
            "is_4_in_5": 1.0 if is_4_in_5 else 0.0,
            "recent_travel_miles": travel_miles,
            "games_last_7_days": float(games_7),
            "games_last_14_days": float(games_14),
        }
