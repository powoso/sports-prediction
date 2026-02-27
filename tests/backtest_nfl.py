"""NFL Elo Backtest — validate model on real historical data.

Downloads 2020-2024 NFL schedule data via nfl_data_py and evaluates
the Elo model out-of-sample: predict BEFORE updating.

Expected results:
- Brier score: ~0.22 (better than coin-flip 0.25)
- Accuracy: ~64%
- Good calibration: predicted 70% events happen ~70% of the time
"""

import sys
from datetime import datetime, timezone

import nfl_data_py as nfl

from core.enums import Sport
from core.models import Game
from models.calibration import brier_score, calibration_curve
from models.elo import EloModel, HOME_FIELD_ELO, expected_score


def run_backtest(seasons=None):
    if seasons is None:
        seasons = list(range(2020, 2025))

    print(f"Downloading NFL schedules for {seasons}...")
    df = nfl.import_schedules(seasons)

    completed = df[
        (df["game_type"].isin(["REG", "POST", "WC", "DIV", "CON", "SB"]))
        & (df["home_score"].notna())
        & (df["away_score"].notna())
    ]
    print(f"Found {len(completed)} completed games")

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
    print(f"Parsed {len(games)} games")

    model = EloModel(sport="nfl")
    hfa = HOME_FIELD_ELO.get("nfl", 48.0)

    predictions = []
    outcomes = []
    correct_count = 0
    current_season = None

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

        if (pred > 0.5 and outcome == 1.0) or (pred < 0.5 and outcome == 0.0):
            correct_count += 1

        model.update(game)

    bs = brier_score(predictions, outcomes)
    accuracy = correct_count / len(predictions) if predictions else 0
    cal = calibration_curve(predictions, outcomes)

    print(f"\n{'='*50}")
    print(f"NFL Elo Backtest Results ({seasons[0]}-{seasons[-1]})")
    print(f"{'='*50}")
    print(f"Games:    {len(predictions)}")
    print(f"Brier:    {bs:.4f}  (coin-flip=0.25, good<0.22)")
    print(f"Accuracy: {accuracy:.1%}")
    print(f"\nCalibration Curve:")
    for c in cal:
        bar = "#" * int(c["count"] / 5)
        print(f"  {c['predicted_avg']:.0%} predicted -> {c['actual_avg']:.1%} actual  ({int(c['count'])} games) {bar}")

    print(f"\nTop 10 Teams:")
    for i, t in enumerate(model.leaderboard()[:10]):
        print(f"  {i+1:2}. {t['team']:4} {t['elo']:.0f}  ({t['games']}g)")

    return bs, accuracy


if __name__ == "__main__":
    bs, acc = run_backtest()
    if bs > 0.25:
        print(f"\nWARNING: Brier score {bs:.4f} is worse than coin-flip (0.25)")
        sys.exit(1)
    print(f"\nPASSED: Model outperforms baseline")
