"""Stadium coordinates, venue types, and timezone data for weather and travel features."""

from __future__ import annotations

from dataclasses import dataclass
from math import asin, cos, radians, sin, sqrt

from core.enums import VenueType


@dataclass(frozen=True)
class Stadium:
    id: str
    name: str
    city: str
    state: str
    lat: float
    lon: float
    venue_type: VenueType
    timezone: str  # IANA timezone
    elevation_ft: int = 0


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two points in miles."""
    R = 3958.8  # Earth radius in miles
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * R * asin(sqrt(a))


def travel_distance(home_team: str, away_team: str, sport: str = "nfl") -> float:
    """Return travel distance in miles for the away team."""
    registry = NFL_STADIUMS if sport == "nfl" else NBA_ARENAS if sport == "nba" else MLB_PARKS
    home_s = registry.get(home_team)
    away_s = registry.get(away_team)
    if home_s is None or away_s is None:
        return 0.0
    return haversine_miles(away_s.lat, away_s.lon, home_s.lat, home_s.lon)


def timezone_diff_hours(home_team: str, away_team: str, sport: str = "nfl") -> int:
    """Rough timezone difference (hours) the away team experiences."""
    tz_offsets = {
        "America/New_York": -5, "America/Chicago": -6, "America/Denver": -7,
        "America/Los_Angeles": -8, "America/Phoenix": -7, "America/Indiana/Indianapolis": -5,
        "US/Eastern": -5, "US/Central": -6, "US/Mountain": -7, "US/Pacific": -8,
    }
    registry = NFL_STADIUMS if sport == "nfl" else NBA_ARENAS if sport == "nba" else MLB_PARKS
    home_s = registry.get(home_team)
    away_s = registry.get(away_team)
    if home_s is None or away_s is None:
        return 0
    h_off = tz_offsets.get(home_s.timezone, -5)
    a_off = tz_offsets.get(away_s.timezone, -5)
    return abs(h_off - a_off)


# ── NFL Stadiums ───────────────────────────────────────────

NFL_STADIUMS: dict[str, Stadium] = {
    "ARI": Stadium("ari", "State Farm Stadium", "Glendale", "AZ", 33.5276, -112.2626, VenueType.RETRACTABLE, "America/Phoenix"),
    "ATL": Stadium("atl", "Mercedes-Benz Stadium", "Atlanta", "GA", 33.7554, -84.4010, VenueType.RETRACTABLE, "America/New_York"),
    "BAL": Stadium("bal", "M&T Bank Stadium", "Baltimore", "MD", 39.2780, -76.6227, VenueType.OUTDOOR, "America/New_York"),
    "BUF": Stadium("buf", "Highmark Stadium", "Orchard Park", "NY", 42.7738, -78.7870, VenueType.OUTDOOR, "America/New_York"),
    "CAR": Stadium("car", "Bank of America Stadium", "Charlotte", "NC", 35.2258, -80.8528, VenueType.OUTDOOR, "America/New_York"),
    "CHI": Stadium("chi", "Soldier Field", "Chicago", "IL", 41.8623, -87.6167, VenueType.OUTDOOR, "America/Chicago"),
    "CIN": Stadium("cin", "Paycor Stadium", "Cincinnati", "OH", 39.0955, -84.5161, VenueType.OUTDOOR, "America/New_York"),
    "CLE": Stadium("cle", "Cleveland Browns Stadium", "Cleveland", "OH", 41.5061, -81.6995, VenueType.OUTDOOR, "America/New_York"),
    "DAL": Stadium("dal", "AT&T Stadium", "Arlington", "TX", 32.7473, -97.0945, VenueType.RETRACTABLE, "America/Chicago"),
    "DEN": Stadium("den", "Empower Field at Mile High", "Denver", "CO", 39.7439, -105.0201, VenueType.OUTDOOR, "America/Denver", elevation_ft=5280),
    "DET": Stadium("det", "Ford Field", "Detroit", "MI", 42.3400, -83.0456, VenueType.DOME, "America/New_York"),
    "GB": Stadium("gb", "Lambeau Field", "Green Bay", "WI", 44.5013, -88.0622, VenueType.OUTDOOR, "America/Chicago"),
    "HOU": Stadium("hou", "NRG Stadium", "Houston", "TX", 29.6847, -95.4107, VenueType.RETRACTABLE, "America/Chicago"),
    "IND": Stadium("ind", "Lucas Oil Stadium", "Indianapolis", "IN", 39.7601, -86.1639, VenueType.RETRACTABLE, "America/Indiana/Indianapolis"),
    "JAX": Stadium("jax", "EverBank Stadium", "Jacksonville", "FL", 30.3239, -81.6373, VenueType.OUTDOOR, "America/New_York"),
    "KC": Stadium("kc", "GEHA Field at Arrowhead Stadium", "Kansas City", "MO", 39.0489, -94.4839, VenueType.OUTDOOR, "America/Chicago"),
    "LA": Stadium("la", "SoFi Stadium", "Inglewood", "CA", 33.9535, -118.3392, VenueType.DOME, "America/Los_Angeles"),
    "LAC": Stadium("lac", "SoFi Stadium", "Inglewood", "CA", 33.9535, -118.3392, VenueType.DOME, "America/Los_Angeles"),
    "LV": Stadium("lv", "Allegiant Stadium", "Las Vegas", "NV", 36.0909, -115.1833, VenueType.DOME, "America/Los_Angeles"),
    "MIA": Stadium("mia", "Hard Rock Stadium", "Miami Gardens", "FL", 25.9580, -80.2389, VenueType.OUTDOOR, "America/New_York"),
    "MIN": Stadium("min", "U.S. Bank Stadium", "Minneapolis", "MN", 44.9736, -93.2575, VenueType.DOME, "America/Chicago"),
    "NE": Stadium("ne", "Gillette Stadium", "Foxborough", "MA", 42.0909, -71.2643, VenueType.OUTDOOR, "America/New_York"),
    "NO": Stadium("no", "Caesars Superdome", "New Orleans", "LA", 29.9511, -90.0812, VenueType.DOME, "America/Chicago"),
    "NYG": Stadium("nyg", "MetLife Stadium", "East Rutherford", "NJ", 40.8128, -74.0742, VenueType.OUTDOOR, "America/New_York"),
    "NYJ": Stadium("nyj", "MetLife Stadium", "East Rutherford", "NJ", 40.8128, -74.0742, VenueType.OUTDOOR, "America/New_York"),
    "PHI": Stadium("phi", "Lincoln Financial Field", "Philadelphia", "PA", 39.9008, -75.1674, VenueType.OUTDOOR, "America/New_York"),
    "PIT": Stadium("pit", "Acrisure Stadium", "Pittsburgh", "PA", 40.4468, -80.0158, VenueType.OUTDOOR, "America/New_York"),
    "SEA": Stadium("sea", "Lumen Field", "Seattle", "WA", 47.5952, -122.3316, VenueType.OUTDOOR, "America/Los_Angeles"),
    "SF": Stadium("sf", "Levi's Stadium", "Santa Clara", "CA", 37.4033, -121.9694, VenueType.OUTDOOR, "America/Los_Angeles"),
    "TB": Stadium("tb", "Raymond James Stadium", "Tampa", "FL", 27.9759, -82.5033, VenueType.OUTDOOR, "America/New_York"),
    "TEN": Stadium("ten", "Nissan Stadium", "Nashville", "TN", 36.1665, -86.7713, VenueType.OUTDOOR, "America/Chicago"),
    "WAS": Stadium("was", "Northwest Stadium", "Landover", "MD", 38.9076, -76.8645, VenueType.OUTDOOR, "America/New_York"),
}

# ── NBA Arenas ─────────────────────────────────────────────

NBA_ARENAS: dict[str, Stadium] = {
    "ATL": Stadium("atl_nba", "State Farm Arena", "Atlanta", "GA", 33.7573, -84.3963, VenueType.INDOOR, "America/New_York"),
    "BOS": Stadium("bos_nba", "TD Garden", "Boston", "MA", 42.3662, -71.0621, VenueType.INDOOR, "America/New_York"),
    "BKN": Stadium("bkn_nba", "Barclays Center", "Brooklyn", "NY", 40.6826, -73.9754, VenueType.INDOOR, "America/New_York"),
    "CHA": Stadium("cha_nba", "Spectrum Center", "Charlotte", "NC", 35.2251, -80.8392, VenueType.INDOOR, "America/New_York"),
    "CHI": Stadium("chi_nba", "United Center", "Chicago", "IL", 41.8807, -87.6742, VenueType.INDOOR, "America/Chicago"),
    "CLE": Stadium("cle_nba", "Rocket Mortgage FieldHouse", "Cleveland", "OH", 41.4965, -81.6882, VenueType.INDOOR, "America/New_York"),
    "DAL": Stadium("dal_nba", "American Airlines Center", "Dallas", "TX", 32.7905, -96.8103, VenueType.INDOOR, "America/Chicago"),
    "DEN": Stadium("den_nba", "Ball Arena", "Denver", "CO", 39.7487, -105.0077, VenueType.INDOOR, "America/Denver", elevation_ft=5280),
    "DET": Stadium("det_nba", "Little Caesars Arena", "Detroit", "MI", 42.3411, -83.0553, VenueType.INDOOR, "America/New_York"),
    "GSW": Stadium("gsw_nba", "Chase Center", "San Francisco", "CA", 37.7680, -122.3877, VenueType.INDOOR, "America/Los_Angeles"),
    "HOU": Stadium("hou_nba", "Toyota Center", "Houston", "TX", 29.7508, -95.3621, VenueType.INDOOR, "America/Chicago"),
    "IND": Stadium("ind_nba", "Gainbridge Fieldhouse", "Indianapolis", "IN", 39.7640, -86.1555, VenueType.INDOOR, "America/Indiana/Indianapolis"),
    "LAC": Stadium("lac_nba", "Intuit Dome", "Inglewood", "CA", 33.9617, -118.3413, VenueType.INDOOR, "America/Los_Angeles"),
    "LAL": Stadium("lal_nba", "Crypto.com Arena", "Los Angeles", "CA", 34.0430, -118.2673, VenueType.INDOOR, "America/Los_Angeles"),
    "MEM": Stadium("mem_nba", "FedExForum", "Memphis", "TN", 35.1382, -90.0508, VenueType.INDOOR, "America/Chicago"),
    "MIA": Stadium("mia_nba", "Kaseya Center", "Miami", "FL", 25.7814, -80.1870, VenueType.INDOOR, "America/New_York"),
    "MIL": Stadium("mil_nba", "Fiserv Forum", "Milwaukee", "WI", 43.0451, -87.9174, VenueType.INDOOR, "America/Chicago"),
    "MIN": Stadium("min_nba", "Target Center", "Minneapolis", "MN", 44.9795, -93.2761, VenueType.INDOOR, "America/Chicago"),
    "NOP": Stadium("nop_nba", "Smoothie King Center", "New Orleans", "LA", 29.9490, -90.0821, VenueType.INDOOR, "America/Chicago"),
    "NYK": Stadium("nyk_nba", "Madison Square Garden", "New York", "NY", 40.7505, -73.9934, VenueType.INDOOR, "America/New_York"),
    "OKC": Stadium("okc_nba", "Paycom Center", "Oklahoma City", "OK", 35.4634, -97.5151, VenueType.INDOOR, "America/Chicago"),
    "ORL": Stadium("orl_nba", "Kia Center", "Orlando", "FL", 28.5392, -81.3839, VenueType.INDOOR, "America/New_York"),
    "PHI": Stadium("phi_nba", "Wells Fargo Center", "Philadelphia", "PA", 39.9012, -75.1720, VenueType.INDOOR, "America/New_York"),
    "PHX": Stadium("phx_nba", "Footprint Center", "Phoenix", "AZ", 33.4457, -112.0712, VenueType.INDOOR, "America/Phoenix"),
    "POR": Stadium("por_nba", "Moda Center", "Portland", "OR", 45.5316, -122.6668, VenueType.INDOOR, "America/Los_Angeles"),
    "SAC": Stadium("sac_nba", "Golden 1 Center", "Sacramento", "CA", 38.5802, -121.4997, VenueType.INDOOR, "America/Los_Angeles"),
    "SAS": Stadium("sas_nba", "Frost Bank Center", "San Antonio", "TX", 29.4270, -98.4375, VenueType.INDOOR, "America/Chicago"),
    "TOR": Stadium("tor_nba", "Scotiabank Arena", "Toronto", "ON", 43.6435, -79.3791, VenueType.INDOOR, "America/New_York"),
    "UTA": Stadium("uta_nba", "Delta Center", "Salt Lake City", "UT", 40.7683, -111.9011, VenueType.INDOOR, "America/Denver", elevation_ft=4226),
    "WAS": Stadium("was_nba", "Capital One Arena", "Washington", "DC", 38.8981, -77.0209, VenueType.INDOOR, "America/New_York"),
}

# ── MLB Parks ──────────────────────────────────────────────

MLB_PARKS: dict[str, Stadium] = {
    "ARI": Stadium("ari_mlb", "Chase Field", "Phoenix", "AZ", 33.4455, -112.0667, VenueType.RETRACTABLE, "America/Phoenix"),
    "ATL": Stadium("atl_mlb", "Truist Park", "Cumberland", "GA", 33.8908, -84.4678, VenueType.OUTDOOR, "America/New_York"),
    "BAL": Stadium("bal_mlb", "Camden Yards", "Baltimore", "MD", 39.2838, -76.6216, VenueType.OUTDOOR, "America/New_York"),
    "BOS": Stadium("bos_mlb", "Fenway Park", "Boston", "MA", 42.3467, -71.0972, VenueType.OUTDOOR, "America/New_York"),
    "CHC": Stadium("chc_mlb", "Wrigley Field", "Chicago", "IL", 41.9484, -87.6553, VenueType.OUTDOOR, "America/Chicago"),
    "CWS": Stadium("cws_mlb", "Guaranteed Rate Field", "Chicago", "IL", 41.8299, -87.6338, VenueType.OUTDOOR, "America/Chicago"),
    "CIN": Stadium("cin_mlb", "Great American Ball Park", "Cincinnati", "OH", 39.0974, -84.5065, VenueType.OUTDOOR, "America/New_York"),
    "CLE": Stadium("cle_mlb", "Progressive Field", "Cleveland", "OH", 41.4962, -81.6852, VenueType.OUTDOOR, "America/New_York"),
    "COL": Stadium("col_mlb", "Coors Field", "Denver", "CO", 39.7559, -104.9942, VenueType.OUTDOOR, "America/Denver", elevation_ft=5200),
    "DET": Stadium("det_mlb", "Comerica Park", "Detroit", "MI", 42.3390, -83.0485, VenueType.OUTDOOR, "America/New_York"),
    "HOU": Stadium("hou_mlb", "Minute Maid Park", "Houston", "TX", 29.7573, -95.3555, VenueType.RETRACTABLE, "America/Chicago"),
    "KC": Stadium("kc_mlb", "Kauffman Stadium", "Kansas City", "MO", 39.0517, -94.4803, VenueType.OUTDOOR, "America/Chicago"),
    "LAA": Stadium("laa_mlb", "Angel Stadium", "Anaheim", "CA", 33.8003, -117.8827, VenueType.OUTDOOR, "America/Los_Angeles"),
    "LAD": Stadium("lad_mlb", "Dodger Stadium", "Los Angeles", "CA", 34.0739, -118.2400, VenueType.OUTDOOR, "America/Los_Angeles"),
    "MIA": Stadium("mia_mlb", "LoanDepot Park", "Miami", "FL", 25.7781, -80.2196, VenueType.RETRACTABLE, "America/New_York"),
    "MIL": Stadium("mil_mlb", "American Family Field", "Milwaukee", "WI", 43.0280, -87.9712, VenueType.RETRACTABLE, "America/Chicago"),
    "MIN": Stadium("min_mlb", "Target Field", "Minneapolis", "MN", 44.9818, -93.2775, VenueType.OUTDOOR, "America/Chicago"),
    "NYM": Stadium("nym_mlb", "Citi Field", "Queens", "NY", 40.7571, -73.8458, VenueType.OUTDOOR, "America/New_York"),
    "NYY": Stadium("nyy_mlb", "Yankee Stadium", "Bronx", "NY", 40.8296, -73.9262, VenueType.OUTDOOR, "America/New_York"),
    "OAK": Stadium("oak_mlb", "Oakland Coliseum", "Oakland", "CA", 37.7516, -122.2005, VenueType.OUTDOOR, "America/Los_Angeles"),
    "PHI": Stadium("phi_mlb", "Citizens Bank Park", "Philadelphia", "PA", 39.9061, -75.1665, VenueType.OUTDOOR, "America/New_York"),
    "PIT": Stadium("pit_mlb", "PNC Park", "Pittsburgh", "PA", 40.4469, -80.0057, VenueType.OUTDOOR, "America/New_York"),
    "SD": Stadium("sd_mlb", "Petco Park", "San Diego", "CA", 32.7076, -117.1570, VenueType.OUTDOOR, "America/Los_Angeles"),
    "SF": Stadium("sf_mlb", "Oracle Park", "San Francisco", "CA", 37.7786, -122.3893, VenueType.OUTDOOR, "America/Los_Angeles"),
    "SEA": Stadium("sea_mlb", "T-Mobile Park", "Seattle", "WA", 47.5914, -122.3325, VenueType.RETRACTABLE, "America/Los_Angeles"),
    "STL": Stadium("stl_mlb", "Busch Stadium", "St. Louis", "MO", 38.6226, -90.1928, VenueType.OUTDOOR, "America/Chicago"),
    "TB": Stadium("tb_mlb", "Tropicana Field", "St. Petersburg", "FL", 27.7682, -82.6534, VenueType.DOME, "America/New_York"),
    "TEX": Stadium("tex_mlb", "Globe Life Field", "Arlington", "TX", 32.7473, -97.0845, VenueType.RETRACTABLE, "America/Chicago"),
    "TOR": Stadium("tor_mlb", "Rogers Centre", "Toronto", "ON", 43.6414, -79.3894, VenueType.RETRACTABLE, "America/New_York"),
    "WAS": Stadium("was_mlb", "Nationals Park", "Washington", "DC", 38.8730, -77.0074, VenueType.OUTDOOR, "America/New_York"),
}


def get_stadium(team: str, sport: str = "nfl") -> Stadium | None:
    """Look up a stadium by team abbreviation and sport."""
    registry = NFL_STADIUMS if sport == "nfl" else NBA_ARENAS if sport == "nba" else MLB_PARKS
    return registry.get(team)


def is_outdoor_game(home_team: str, sport: str = "nfl") -> bool:
    """Check if a game will be played outdoors (weather-relevant)."""
    stadium = get_stadium(home_team, sport)
    if stadium is None:
        return True  # Default to outdoor if unknown
    return stadium.venue_type == VenueType.OUTDOOR
