"""NFL situational features: rest, travel, dome/outdoor, weather adjustments.

These factors are well-documented edges in NFL prediction:
- Teams on short rest (Thursday games) perform ~2-3 points worse
- Cross-country travel (3+ timezone changes) costs ~1-2 points
- Dome teams playing outdoors in cold weather lose ~1-2 points
- Altitude (Denver) has a measurable effect on visiting teams
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from core.enums import VenueType
from core.models import Game, GameWeather
from core.types import FeatureDict, TeamAbbr
from data.stadiums import (
    NFL_STADIUMS,
    get_stadium,
    haversine_miles,
    is_outdoor_game,
    timezone_diff_hours,
    travel_distance,
)


class NFLSituationalEngine:
    """Compute situational adjustment features for NFL games."""

    def compute_features(
        self,
        game: Game,
        home_prev_game: Game | None = None,
        away_prev_game: Game | None = None,
    ) -> FeatureDict:
        """Compute all situational features for a game.

        Args:
            game: The upcoming game.
            home_prev_game: Home team's most recent game (for rest calculation).
            away_prev_game: Away team's most recent game (for rest calculation).

        Returns:
            Dict of situational features.
        """
        features: FeatureDict = {}

        # Rest days
        features["home_rest_days"] = self._rest_days(game.game_date, home_prev_game)
        features["away_rest_days"] = self._rest_days(game.game_date, away_prev_game)
        features["rest_advantage"] = features["home_rest_days"] - features["away_rest_days"]

        # Short rest flags
        features["home_short_rest"] = 1.0 if features["home_rest_days"] <= 5 else 0.0
        features["away_short_rest"] = 1.0 if features["away_rest_days"] <= 5 else 0.0

        # Travel distance (away team only; home team is at home)
        features["away_travel_miles"] = travel_distance(game.home_team, game.away_team, "nfl")

        # Timezone change for away team
        features["away_tz_change"] = float(timezone_diff_hours(game.home_team, game.away_team, "nfl"))

        # Dome / outdoor matchup
        home_stadium = get_stadium(game.home_team, "nfl")
        away_stadium = get_stadium(game.away_team, "nfl")

        features["game_is_outdoor"] = 1.0 if is_outdoor_game(game.home_team, "nfl") else 0.0
        features["home_is_dome_team"] = 1.0 if (
            home_stadium and home_stadium.venue_type in (VenueType.DOME, VenueType.RETRACTABLE)
        ) else 0.0
        features["away_is_dome_team"] = 1.0 if (
            away_stadium and away_stadium.venue_type in (VenueType.DOME, VenueType.RETRACTABLE)
        ) else 0.0

        # Dome team playing outdoors (disadvantage for them)
        features["dome_team_outdoors"] = (
            1.0 if features["away_is_dome_team"] and features["game_is_outdoor"] else 0.0
        )

        # Altitude factor (Denver home games)
        if home_stadium and home_stadium.elevation_ft >= 5000:
            features["altitude_advantage"] = 1.0
        else:
            features["altitude_advantage"] = 0.0

        # Weather features (if available)
        if game.weather:
            features.update(self._weather_features(game.weather))
        else:
            features["temperature_f"] = 65.0
            features["wind_speed_mph"] = 5.0
            features["precipitation_prob"] = 0.0
            features["cold_game"] = 0.0
            features["high_wind"] = 0.0

        # Divisional rivalry flag
        if home_stadium and away_stadium:
            # Simple heuristic: teams in same division play twice/year
            features["is_divisional"] = 0.0  # Will be computed from schedule data

        return features

    def _rest_days(self, game_date: datetime, prev_game: Game | None) -> float:
        """Compute rest days since previous game. Default 7 if unknown."""
        if prev_game is None:
            return 7.0
        delta = game_date - prev_game.game_date
        return max(0.0, delta.days)

    def _weather_features(self, weather: GameWeather) -> FeatureDict:
        """Extract numerical features from weather data."""
        temp = weather.temperature_f or 65.0
        wind = weather.wind_speed_mph or 5.0
        precip = weather.precipitation_prob or 0.0

        return {
            "temperature_f": temp,
            "wind_speed_mph": wind,
            "precipitation_prob": precip,
            "cold_game": 1.0 if temp < 35 else 0.0,
            "high_wind": 1.0 if wind > 15 else 0.0,
            "rain_likely": 1.0 if precip > 0.5 else 0.0,
            # Wind chill approximation (if cold and windy, compounds the effect)
            "wind_chill_factor": max(0.0, (50.0 - temp) * wind / 100.0) if temp < 50 else 0.0,
        }
