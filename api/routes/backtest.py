"""Backtest endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter

from models.calibration import brier_score, calibration_curve
from models.elo import EloModel

router = APIRouter(tags=["backtest"])

_backtest_cache: dict[str, dict] = {}


@router.get("/backtest/nfl")
def run_nfl_backtest(seasons: str = "2020-2024"):
    """Run NFL Elo backtest and return results."""
    cache_key = f"nfl_{seasons}"
    if cache_key in _backtest_cache:
        return _backtest_cache[cache_key]

    import nfl_data_py as nfl
    from core.enums import Sport
    from core.models import Game

    parts = seasons.split("-")
    season_list = list(range(int(parts[0]), int(parts[-1]) + 1))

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

    model = EloModel(sport="nfl")
    predictions = []
    outcomes = []
    per_game = []
    sorted_games = sorted(games, key=lambda g: g.game_date)
    current_season = None

    for game in sorted_games:
        if current_season is not None and game.season != current_season:
            model.new_season()
        current_season = game.season

        pred = model.predict(game)
        p = pred.home_win_prob
        o = 1.0 if game.home_score > game.away_score else 0.0
        predictions.append(p)
        outcomes.append(o)

        per_game.append({
            "game_id": game.game_id,
            "season": game.season,
            "week": game.week,
            "home": game.home_team,
            "away": game.away_team,
            "home_score": game.home_score,
            "away_score": game.away_score,
            "pred": round(p, 4),
            "outcome": o,
            "correct": (p > 0.5 and o == 1.0) or (p < 0.5 and o == 0.0),
        })

        model.update(game)

    bs = brier_score(predictions, outcomes)
    curve = calibration_curve(predictions, outcomes, n_bins=10)

    correct = sum(1 for g in per_game if g["correct"])
    accuracy = correct / len(per_game) if per_game else 0

    # Per-season metrics
    season_metrics = {}
    by_season: dict[int, tuple[list, list]] = {}
    for g, p, o in zip(sorted_games, predictions, outcomes):
        s = g.season
        if s not in by_season:
            by_season[s] = ([], [])
        by_season[s][0].append(p)
        by_season[s][1].append(o)

    for s, (ps, os) in sorted(by_season.items()):
        c = sum(1 for p, o in zip(ps, os) if (p > 0.5 and o == 1.0) or (p < 0.5 and o == 0.0))
        season_metrics[str(s)] = {
            "brier": round(brier_score(ps, os), 4),
            "accuracy": round(c / len(ps), 4),
            "games": len(ps),
        }

    # Elo history for chart (sample every 10 games)
    rankings = model.leaderboard(min_games=10)

    result = {
        "sport": "nfl",
        "seasons": season_list,
        "total_games": len(per_game),
        "brier_score": round(bs, 4),
        "accuracy": round(accuracy, 4),
        "calibration_curve": [
            {
                "bin": round(b["bin_center"], 2),
                "predicted": round(b["predicted_avg"], 4),
                "actual": round(b["actual_avg"], 4),
                "count": int(b["count"]),
            }
            for b in curve
        ],
        "season_metrics": season_metrics,
        "rankings": rankings[:15],
        "recent_games": per_game[-50:],
    }

    _backtest_cache[cache_key] = result
    return result
