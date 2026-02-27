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


def _get_model(sport: str) -> EloModel:
    if sport not in _models:
        _models[sport] = EloModel(sport=sport)
    return _models[sport]


@router.get("/elo/rankings/{sport}")
def get_elo_rankings(sport: str, min_games: int = Query(5, ge=1)):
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
