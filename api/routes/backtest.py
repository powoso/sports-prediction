"""Backtest endpoints — run historical validation of the Elo model."""

from __future__ import annotations

from fastapi import APIRouter

from models.calibration import brier_score, calibration_curve

router = APIRouter(tags=["backtest"])

_cache: dict[str, dict] = {}


@router.get("/backtest/nfl")
def run_nfl_backtest(seasons: str = "2021-2024"):
    """Run the NFL Elo backtest on real historical data.

    Downloads schedule data via nfl_data_py and evaluates the Elo model
    out-of-sample (predict before update).
    """
    if seasons in _cache:
        return _cache[seasons]

    import nfl_data_py as nfl
    from datetime import datetime, timezone
    from core.enums import Sport
    from core.models import Game
    from models.elo import EloModel, HOME_FIELD_ELO, expected_score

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

    games.sort(key=lambda g: g.game_date)

    model = EloModel(sport="nfl")
    hfa = HOME_FIELD_ELO.get("nfl", 48.0)

    predictions = []
    outcomes = []
    recent_games = []
    current_season = None
    season_preds: dict[int, list] = {}
    season_outs: dict[int, list] = {}

    for game in games:
        if current_season is not None and game.season != current_season:
            model.new_season()
        current_season = game.season

        home_elo = model.get_rating(game.home_team)
        away_elo = model.get_rating(game.away_team)
        pred = expected_score(home_elo + hfa, away_elo)
        outcome = 1.0 if game.home_score > game.away_score else 0.0

        predictions.append(pred)
        outcomes.append(outcome)

        season_preds.setdefault(game.season, []).append(pred)
        season_outs.setdefault(game.season, []).append(outcome)

        correct = (pred > 0.5 and outcome == 1.0) or (pred < 0.5 and outcome == 0.0)
        recent_games.append({
            "game_id": game.game_id,
            "season": game.season,
            "week": game.week or 0,
            "home": game.home_team,
            "away": game.away_team,
            "home_score": game.home_score,
            "away_score": game.away_score,
            "pred": round(pred, 4),
            "outcome": outcome,
            "correct": correct,
        })

        model.update(game)

    bs = brier_score(predictions, outcomes)
    acc = sum(1 for p, o in zip(predictions, outcomes)
              if (p > 0.5 and o == 1.0) or (p < 0.5 and o == 0.0)) / max(len(predictions), 1)

    cal_curve = calibration_curve(predictions, outcomes, n_bins=10)
    cal_points = [
        {"predicted": c["predicted_avg"], "actual": c["actual_avg"], "count": int(c["count"])}
        for c in cal_curve
    ]

    season_metrics = {}
    for s in sorted(season_preds.keys()):
        sp, so = season_preds[s], season_outs[s]
        s_bs = brier_score(sp, so)
        s_acc = sum(1 for p, o in zip(sp, so)
                    if (p > 0.5 and o == 1.0) or (p < 0.5 and o == 0.0)) / max(len(sp), 1)
        season_metrics[str(s)] = {"brier": round(s_bs, 4), "accuracy": round(s_acc, 4), "games": len(sp)}

    result = {
        "sport": "nfl",
        "seasons": season_list,
        "total_games": len(predictions),
        "brier_score": round(bs, 4),
        "accuracy": round(acc, 4),
        "calibration_curve": cal_points,
        "season_metrics": season_metrics,
        "rankings": model.leaderboard(min_games=1),
        "recent_games": recent_games[-20:],
    }

    _cache[seasons] = result
    return result
