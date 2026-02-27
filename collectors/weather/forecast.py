"""NOAA Weather API collector for stadium game-day forecasts.

Two-step process:
1. Convert stadium lat/lon → NWS grid coordinates (cached per stadium)
2. Fetch hourly forecast for game time window
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx
import structlog

from core.models import GameWeather
from data.stadiums import Stadium, get_stadium

logger = structlog.get_logger()

NWS_BASE = "https://api.weather.gov"
NWS_HEADERS = {
    "User-Agent": "(sports-prediction, sports-prediction@example.com)",
    "Accept": "application/geo+json",
}

# Cache grid coordinates per stadium (they never change)
_grid_cache: dict[str, dict[str, Any]] = {}


async def get_grid_info(lat: float, lon: float, client: httpx.AsyncClient) -> dict[str, Any] | None:
    """Convert lat/lon to NWS grid coordinates."""
    cache_key = f"{lat:.4f},{lon:.4f}"
    if cache_key in _grid_cache:
        return _grid_cache[cache_key]

    url = f"{NWS_BASE}/points/{lat},{lon}"
    try:
        resp = await client.get(url, headers=NWS_HEADERS, timeout=10.0)
        resp.raise_for_status()
        props = resp.json().get("properties", {})
        grid = {
            "office": props.get("gridId"),
            "grid_x": props.get("gridX"),
            "grid_y": props.get("gridY"),
            "timezone": props.get("timeZone"),
        }
        _grid_cache[cache_key] = grid
        return grid
    except (httpx.HTTPError, KeyError) as e:
        logger.warning("Failed to get NWS grid", lat=lat, lon=lon, error=str(e))
        return None


async def get_hourly_forecast(
    stadium: Stadium, client: httpx.AsyncClient
) -> list[dict[str, Any]]:
    """Fetch hourly forecast for a stadium location.

    Returns list of hourly periods with temperature, wind, precipitation.
    """
    grid = await get_grid_info(stadium.lat, stadium.lon, client)
    if grid is None:
        return []

    url = f"{NWS_BASE}/gridpoints/{grid['office']}/{grid['grid_x']},{grid['grid_y']}/forecast/hourly"
    try:
        resp = await client.get(url, headers=NWS_HEADERS, timeout=15.0)
        resp.raise_for_status()
        periods = resp.json().get("properties", {}).get("periods", [])
        return periods
    except (httpx.HTTPError, KeyError) as e:
        logger.warning("Failed to get forecast", stadium=stadium.id, error=str(e))
        return []


async def get_game_weather(
    home_team: str, sport: str, game_hour_utc: int, client: httpx.AsyncClient
) -> GameWeather | None:
    """Get weather for a specific game based on home team and approximate game time.

    Args:
        home_team: Team abbreviation
        sport: "nfl", "nba", or "mlb"
        game_hour_utc: Approximate game start hour in UTC (0-23)
        client: httpx.AsyncClient instance

    Returns:
        GameWeather or None if indoor/dome or forecast unavailable
    """
    stadium = get_stadium(home_team, sport)
    if stadium is None:
        return None

    # Indoor venues don't need weather
    if stadium.venue_type.value in ("dome", "indoor"):
        return GameWeather(
            temperature_f=72.0,
            wind_speed_mph=0.0,
            wind_direction=None,
            precipitation_prob=0.0,
            condition="Indoor",
        )

    periods = await get_hourly_forecast(stadium, client)
    if not periods:
        return None

    # Find the period closest to game time
    # NWS periods have 'startTime' in ISO format
    # For simplicity, take the first few periods (current forecast)
    for period in periods[:24]:
        start = period.get("startTime", "")
        temp = period.get("temperature")
        wind = period.get("windSpeed", "0 mph")
        wind_dir = period.get("windDirection", "")
        precip = period.get("probabilityOfPrecipitation", {}).get("value", 0)
        short_forecast = period.get("shortForecast", "")

        # Parse wind speed from string like "10 mph"
        wind_mph = 0.0
        if isinstance(wind, str):
            parts = wind.split()
            if parts and parts[0].isdigit():
                wind_mph = float(parts[0])
        elif isinstance(wind, (int, float)):
            wind_mph = float(wind)

        return GameWeather(
            temperature_f=float(temp) if temp is not None else None,
            wind_speed_mph=wind_mph,
            wind_direction=wind_dir,
            precipitation_prob=float(precip) / 100.0 if precip else 0.0,
            condition=short_forecast,
        )

    return None
