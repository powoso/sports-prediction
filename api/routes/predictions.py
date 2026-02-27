"""Prediction endpoints — matchup probabilities and team metadata."""

from __future__ import annotations

from fastapi import APIRouter

from models.elo import HOME_FIELD_ELO, expected_score

router = APIRouter(tags=["predictions"])

NFL_TEAMS = {
    "KC": {"name": "Chiefs", "city": "Kansas City", "conf": "AFC", "div": "West"},
    "BUF": {"name": "Bills", "city": "Buffalo", "conf": "AFC", "div": "East"},
    "BAL": {"name": "Ravens", "city": "Baltimore", "conf": "AFC", "div": "North"},
    "DET": {"name": "Lions", "city": "Detroit", "conf": "NFC", "div": "North"},
    "PHI": {"name": "Eagles", "city": "Philadelphia", "conf": "NFC", "div": "East"},
    "SF": {"name": "49ers", "city": "San Francisco", "conf": "NFC", "div": "West"},
    "DAL": {"name": "Cowboys", "city": "Dallas", "conf": "NFC", "div": "East"},
    "MIA": {"name": "Dolphins", "city": "Miami", "conf": "AFC", "div": "East"},
    "CIN": {"name": "Bengals", "city": "Cincinnati", "conf": "AFC", "div": "North"},
    "HOU": {"name": "Texans", "city": "Houston", "conf": "AFC", "div": "South"},
    "CLE": {"name": "Browns", "city": "Cleveland", "conf": "AFC", "div": "North"},
    "JAX": {"name": "Jaguars", "city": "Jacksonville", "conf": "AFC", "div": "South"},
    "GB": {"name": "Packers", "city": "Green Bay", "conf": "NFC", "div": "North"},
    "LAR": {"name": "Rams", "city": "Los Angeles", "conf": "NFC", "div": "West"},
    "NYJ": {"name": "Jets", "city": "New York", "conf": "AFC", "div": "East"},
    "PIT": {"name": "Steelers", "city": "Pittsburgh", "conf": "AFC", "div": "North"},
    "SEA": {"name": "Seahawks", "city": "Seattle", "conf": "NFC", "div": "West"},
    "TB": {"name": "Buccaneers", "city": "Tampa Bay", "conf": "NFC", "div": "South"},
    "MIN": {"name": "Vikings", "city": "Minnesota", "conf": "NFC", "div": "North"},
    "ATL": {"name": "Falcons", "city": "Atlanta", "conf": "NFC", "div": "South"},
    "NO": {"name": "Saints", "city": "New Orleans", "conf": "NFC", "div": "South"},
    "LAC": {"name": "Chargers", "city": "Los Angeles", "conf": "AFC", "div": "West"},
    "DEN": {"name": "Broncos", "city": "Denver", "conf": "AFC", "div": "West"},
    "IND": {"name": "Colts", "city": "Indianapolis", "conf": "AFC", "div": "South"},
    "LV": {"name": "Raiders", "city": "Las Vegas", "conf": "AFC", "div": "West"},
    "CHI": {"name": "Bears", "city": "Chicago", "conf": "NFC", "div": "North"},
    "WAS": {"name": "Commanders", "city": "Washington", "conf": "NFC", "div": "East"},
    "TEN": {"name": "Titans", "city": "Tennessee", "conf": "AFC", "div": "South"},
    "ARI": {"name": "Cardinals", "city": "Arizona", "conf": "NFC", "div": "West"},
    "NYG": {"name": "Giants", "city": "New York", "conf": "NFC", "div": "East"},
    "CAR": {"name": "Panthers", "city": "Carolina", "conf": "NFC", "div": "South"},
    "NE": {"name": "Patriots", "city": "New England", "conf": "AFC", "div": "East"},
}


@router.get("/predictions/matchups")
def get_matchups(sport: str = "nfl"):
    """Generate matchup predictions for top teams."""
    from api.routes.elo import _get_model

    model = _get_model(sport)
    hfa = HOME_FIELD_ELO.get(sport, 48.0)

    # Get top 16 teams by rating, or use default NFL teams
    if model.ratings:
        teams = [t["team"] for t in model.leaderboard(min_games=1)][:16]
    else:
        teams = list(NFL_TEAMS.keys())[:16]

    matchups = []
    for i in range(0, len(teams) - 1, 2):
        home = teams[i]
        away = teams[i + 1]

        home_elo = model.get_rating(home)
        away_elo = model.get_rating(away)
        home_prob = expected_score(home_elo + hfa, away_elo)

        home_meta = NFL_TEAMS.get(home, {"name": home, "city": home})
        away_meta = NFL_TEAMS.get(away, {"name": away, "city": away})

        matchups.append({
            "game_id": f"{home}-{away}",
            "home_team": home,
            "away_team": away,
            "home_elo": round(home_elo, 1),
            "away_elo": round(away_elo, 1),
            "home_win_prob": round(home_prob, 4),
            "away_win_prob": round(1 - home_prob, 4),
            "predicted_spread": round(-(home_elo + hfa - away_elo) / 25.0, 1),
            "home_name": home_meta.get("name", home),
            "away_name": away_meta.get("name", away),
            "home_city": home_meta.get("city", home),
            "away_city": away_meta.get("city", away),
            "spread": round(-(home_elo + hfa - away_elo) / 25.0, 1),
            "confidence": round(model._confidence_from_games(home, away), 2),
        })

    return {"sport": sport, "matchups": matchups}


@router.get("/predictions/teams")
def get_teams(sport: str = "nfl"):
    """Get team metadata."""
    teams = [
        {"abbr": k, "name": v["name"], "city": v["city"], "conf": v["conf"], "div": v["div"]}
        for k, v in NFL_TEAMS.items()
    ]
    return {"sport": sport, "teams": teams}
