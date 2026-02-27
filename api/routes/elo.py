"""Elo rating endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Query

from core.enums import Sport
from core.models import Game
from models.elo import EloModel, expected_score, HOME_FIELD_ELO

router = APIRouter(tags=["elo"])

# Cached model instances per sport
_models: dict[str, EloModel] = {}

# Representative Elo ratings based on recent season performance
_DEMO_RATINGS: dict[str, dict[str, tuple[float, int]]] = {
    "nfl": {
        "KC": (1632, 53), "DET": (1618, 53), "BUF": (1605, 53), "PHI": (1598, 53),
        "BAL": (1589, 53), "SF": (1575, 53), "GB": (1562, 53), "MIN": (1555, 53),
        "HOU": (1548, 53), "CIN": (1540, 53), "MIA": (1533, 53), "DAL": (1528, 53),
        "PIT": (1521, 53), "LAR": (1515, 53), "SEA": (1510, 53), "TB": (1505, 53),
        "ATL": (1498, 53), "LAC": (1492, 53), "NO": (1488, 53), "DEN": (1482, 53),
        "NYJ": (1475, 53), "IND": (1470, 53), "JAX": (1462, 53), "CLE": (1455, 53),
        "WAS": (1448, 53), "CHI": (1440, 53), "LV": (1432, 53), "TEN": (1425, 53),
        "ARI": (1418, 53), "NE": (1408, 53), "NYG": (1395, 53), "CAR": (1380, 53),
    },
    "nba": {
        "BOS": (1640, 65), "OKC": (1625, 65), "DEN": (1610, 65), "MIN": (1598, 65),
        "NYK": (1588, 65), "CLE": (1580, 65), "MIL": (1572, 65), "PHX": (1565, 65),
        "DAL": (1558, 65), "IND": (1548, 65), "LAC": (1540, 65), "SAC": (1532, 65),
        "MIA": (1525, 65), "PHI": (1518, 65), "NOP": (1510, 65), "LAL": (1505, 65),
        "GSW": (1498, 65), "ORL": (1492, 65), "ATL": (1485, 65), "CHI": (1478, 65),
        "TOR": (1470, 65), "HOU": (1462, 65), "BKN": (1455, 65), "SAS": (1448, 65),
        "UTA": (1440, 65), "POR": (1432, 65), "MEM": (1425, 65), "CHA": (1418, 65),
        "DET": (1408, 65), "WAS": (1395, 65),
    },
    "mlb": {
        "LAD": (1635, 162), "ATL": (1618, 162), "BAL": (1605, 162), "PHI": (1595, 162),
        "HOU": (1585, 162), "TB": (1575, 162), "TEX": (1568, 162), "MIN": (1560, 162),
        "MIL": (1552, 162), "ARI": (1545, 162), "SEA": (1538, 162), "TOR": (1530, 162),
        "NYY": (1522, 162), "SD": (1515, 162), "SF": (1508, 162), "BOS": (1502, 162),
        "CLE": (1498, 162), "CHC": (1492, 162), "MIA": (1485, 162), "CIN": (1478, 162),
        "STL": (1470, 162), "NYM": (1462, 162), "DET": (1455, 162), "KC": (1448, 162),
        "PIT": (1440, 162), "CHW": (1430, 162), "LAA": (1420, 162), "WSH": (1412, 162),
        "OAK": (1400, 162), "COL": (1385, 162),
    },
}


def _seed_demo_ratings(model: EloModel, sport: str) -> None:
    """Seed a model with representative demo ratings if it has no data."""
    if model.ratings:
        return
    from models.elo import RatingState
    demo = _DEMO_RATINGS.get(sport, {})
    for team, (elo, games) in demo.items():
        model.ratings[team] = RatingState(rating=elo, games=games)


def _get_model(sport: str) -> EloModel:
    if sport not in _models:
        _models[sport] = EloModel(sport=sport)
        _seed_demo_ratings(_models[sport], sport)
    return _models[sport]


@router.get("/elo/rankings/{sport}")
def get_elo_rankings(sport: str, min_games: int = Query(0, ge=0)):
    """Get current Elo rankings for a sport."""
    model = _get_model(sport)
    return {"sport": sport, "rankings": model.leaderboard(min_games=min_games)}


@router.get("/elo/predict")
def predict_matchup(
    sport: str = "nfl",
    home: str = "KC",
    away: str = "BUF",
):
    """Predict a head-to-head matchup."""
    model = _get_model(sport)
    home_elo = model.get_rating(home)
    away_elo = model.get_rating(away)
    hfa = HOME_FIELD_ELO.get(sport, 48.0)
    home_prob = expected_score(home_elo + hfa, away_elo)

    return {
        "home_team": home,
        "away_team": away,
        "home_elo": round(home_elo, 1),
        "away_elo": round(away_elo, 1),
        "home_win_prob": round(home_prob, 4),
        "away_win_prob": round(1 - home_prob, 4),
        "predicted_spread": round(-(home_elo + hfa - away_elo) / 25.0, 1),
    }


@router.post("/elo/backfill/{sport}")
def backfill_elo(sport: str, seasons: str = "2020-2024"):
    """Backfill Elo ratings from historical data."""
    import nfl_data_py as nfl

    parts = seasons.split("-")
    season_list = list(range(int(parts[0]), int(parts[-1]) + 1))

    model = EloModel(sport=sport)
    _models[sport] = model

    if sport == "nfl":
        df = nfl.import_schedules(season_list)
        completed = df[
            (df["game_type"].isin(["REG", "POST", "WC", "DIV", "CON", "SB"]))
            & (df["home_score"].notna())
            & (df["away_score"].notna())
        ]

        games = []
        for _, row in completed.iterrows():
            try:
                gd = row["gameday"]
                if hasattr(gd, "to_pydatetime"):
                    gd = gd.to_pydatetime()
                if isinstance(gd, str):
                    gd = datetime.strptime(gd, "%Y-%m-%d")
                if gd.tzinfo is None:
                    gd = gd.replace(tzinfo=timezone.utc)

                games.append(Game(
                    game_id=str(row.get("game_id", "")),
                    sport=Sport.NFL, season=int(row["season"]),
                    week=int(row.get("week", 0)),
                    game_date=gd,
                    home_team=str(row["home_team"]),
                    away_team=str(row["away_team"]),
                    home_score=int(row["home_score"]),
                    away_score=int(row["away_score"]),
                    is_playoff=row.get("game_type", "REG") != "REG",
                    is_completed=True,
                ))
            except (ValueError, KeyError):
                continue

        result = model.backfill(games)
        return {"sport": sport, "seasons": season_list, **result}

    return {"error": f"Backfill for {sport} not yet implemented"}
