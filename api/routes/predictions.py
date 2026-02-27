"""Game prediction endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from models.elo import EloModel, HOME_FIELD_ELO, expected_score

router = APIRouter(tags=["predictions"])

# NFL team metadata for display
NFL_TEAMS = {
    "ARI": {"name": "Cardinals", "city": "Arizona", "conf": "NFC", "div": "West"},
    "ATL": {"name": "Falcons", "city": "Atlanta", "conf": "NFC", "div": "South"},
    "BAL": {"name": "Ravens", "city": "Baltimore", "conf": "AFC", "div": "North"},
    "BUF": {"name": "Bills", "city": "Buffalo", "conf": "AFC", "div": "East"},
    "CAR": {"name": "Panthers", "city": "Carolina", "conf": "NFC", "div": "South"},
    "CHI": {"name": "Bears", "city": "Chicago", "conf": "NFC", "div": "North"},
    "CIN": {"name": "Bengals", "city": "Cincinnati", "conf": "AFC", "div": "North"},
    "CLE": {"name": "Browns", "city": "Cleveland", "conf": "AFC", "div": "North"},
    "DAL": {"name": "Cowboys", "city": "Dallas", "conf": "NFC", "div": "East"},
    "DEN": {"name": "Broncos", "city": "Denver", "conf": "AFC", "div": "West"},
    "DET": {"name": "Lions", "city": "Detroit", "conf": "NFC", "div": "North"},
    "GB": {"name": "Packers", "city": "Green Bay", "conf": "NFC", "div": "North"},
    "HOU": {"name": "Texans", "city": "Houston", "conf": "AFC", "div": "South"},
    "IND": {"name": "Colts", "city": "Indianapolis", "conf": "AFC", "div": "South"},
    "JAX": {"name": "Jaguars", "city": "Jacksonville", "conf": "AFC", "div": "South"},
    "KC": {"name": "Chiefs", "city": "Kansas City", "conf": "AFC", "div": "West"},
    "LA": {"name": "Rams", "city": "Los Angeles", "conf": "NFC", "div": "West"},
    "LAC": {"name": "Chargers", "city": "Los Angeles", "conf": "AFC", "div": "West"},
    "LV": {"name": "Raiders", "city": "Las Vegas", "conf": "AFC", "div": "West"},
    "MIA": {"name": "Dolphins", "city": "Miami", "conf": "AFC", "div": "East"},
    "MIN": {"name": "Vikings", "city": "Minnesota", "conf": "NFC", "div": "North"},
    "NE": {"name": "Patriots", "city": "New England", "conf": "AFC", "div": "East"},
    "NO": {"name": "Saints", "city": "New Orleans", "conf": "NFC", "div": "South"},
    "NYG": {"name": "Giants", "city": "New York", "conf": "NFC", "div": "East"},
    "NYJ": {"name": "Jets", "city": "New York", "conf": "AFC", "div": "East"},
    "PHI": {"name": "Eagles", "city": "Philadelphia", "conf": "NFC", "div": "East"},
    "PIT": {"name": "Steelers", "city": "Pittsburgh", "conf": "AFC", "div": "North"},
    "SEA": {"name": "Seahawks", "city": "Seattle", "conf": "NFC", "div": "West"},
    "SF": {"name": "49ers", "city": "San Francisco", "conf": "NFC", "div": "West"},
    "TB": {"name": "Buccaneers", "city": "Tampa Bay", "conf": "NFC", "div": "South"},
    "TEN": {"name": "Titans", "city": "Tennessee", "conf": "AFC", "div": "South"},
    "WAS": {"name": "Commanders", "city": "Washington", "conf": "NFC", "div": "East"},
}


@router.get("/predictions/matchups")
def get_sample_matchups(sport: str = "nfl"):
    """Generate predictions for sample matchups."""
    from api.routes.elo import _get_model

    model = _get_model(sport)
    hfa = HOME_FIELD_ELO.get(sport, 48.0)

    # Generate top matchups from all teams
    teams = list(model.ratings.keys()) if model.ratings else list(NFL_TEAMS.keys())[:16]
    if len(teams) < 2:
        teams = list(NFL_TEAMS.keys())[:16]

    matchups = []
    # Create round-robin pairs (top matchups)
    import itertools
    pairs = list(itertools.combinations(teams[:16], 2))[:20]

    for home, away in pairs:
        home_elo = model.get_rating(home)
        away_elo = model.get_rating(away)
        home_prob = expected_score(home_elo + hfa, away_elo)
        spread = -(home_elo + hfa - away_elo) / 25.0

        home_meta = NFL_TEAMS.get(home, {"name": home, "city": home, "conf": "", "div": ""})
        away_meta = NFL_TEAMS.get(away, {"name": away, "city": away, "conf": "", "div": ""})

        matchups.append({
            "home_team": home,
            "away_team": away,
            "home_name": home_meta["name"],
            "away_name": away_meta["name"],
            "home_city": home_meta["city"],
            "away_city": away_meta["city"],
            "home_elo": round(home_elo, 1),
            "away_elo": round(away_elo, 1),
            "home_win_prob": round(home_prob, 4),
            "away_win_prob": round(1 - home_prob, 4),
            "spread": round(spread, 1),
            "confidence": round(min(0.95, abs(home_prob - 0.5) * 2 + 0.5), 2),
        })

    matchups.sort(key=lambda m: abs(m["home_win_prob"] - 0.5), reverse=True)
    return {"sport": sport, "matchups": matchups}


@router.get("/predictions/teams")
def get_teams(sport: str = "nfl"):
    """Get all teams for a sport."""
    if sport == "nfl":
        return {"teams": [
            {"abbr": k, **v} for k, v in NFL_TEAMS.items()
        ]}
    return {"teams": []}
