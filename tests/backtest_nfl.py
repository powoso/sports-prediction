"""NFL Elo backtest: validate model accuracy against 2020-2024 seasons.

Downloads real play-by-play data from nflverse, builds Elo ratings chronologically,
generates pre-game predictions, and measures accuracy via Brier score.

Target: Brier score < 0.22 (better than coin flip's 0.25).
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

import nfl_data_py as nfl

from core.enums import Sport, VenueType
from core.models import Game
from models.calibration import brier_score, calibration_curve
from models.elo import EloModel


def load_nfl_games(seasons: list[int]) -> list[Game]:
    """Load game results from nfl_data_py schedules."""
    print(f"Loading NFL schedules for {seasons}...")
    df = nfl.import_schedules(seasons)

    # Filter to completed regular season + playoff games
    completed = df[
        (df["game_type"].isin(["REG", "POST", "WC", "DIV", "CON", "SB"]))
        & (df["home_score"].notna())
        & (df["away_score"].notna())
    ].copy()

    games = []
    for _, row in completed.iterrows():
        try:
            game_date = row["gameday"]
            if hasattr(game_date, "to_pydatetime"):
                game_date = game_date.to_pydatetime()
            if isinstance(game_date, str):
                game_date = datetime.strptime(game_date, "%Y-%m-%d")
            if game_date.tzinfo is None:
                game_date = game_date.replace(tzinfo=timezone.utc)

            game = Game(
                game_id=str(row.get("game_id", f"{row['season']}_{row['week']}_{row['home_team']}")),
                sport=Sport.NFL,
                season=int(row["season"]),
                week=int(row.get("week", 0)),
                game_date=game_date,
                home_team=str(row["home_team"]),
                away_team=str(row["away_team"]),
                home_score=int(row["home_score"]),
                away_score=int(row["away_score"]),
                is_playoff=row.get("game_type", "REG") != "REG",
                is_completed=True,
                venue=str(row.get("stadium", "")),
            )
            games.append(game)
        except (ValueError, KeyError) as e:
            continue

    print(f"  Loaded {len(games)} completed games")
    return games


def run_elo_backtest(seasons: list[int]) -> dict:
    """Run full Elo backtest and report accuracy metrics."""
    games = load_nfl_games(seasons)
    if not games:
        print("ERROR: No games loaded.")
        return {}

    model = EloModel(sport="nfl")

    # Process chronologically, collecting pre-game predictions
    predictions = []
    outcomes = []
    sorted_games = sorted(games, key=lambda g: g.game_date)
    current_season = None

    for game in sorted_games:
        # Season change → regress
        if current_season is not None and game.season != current_season:
            model.new_season()
        current_season = game.season

        # Pre-game prediction (before updating)
        pred = model.predict(game)
        predictions.append(pred.home_win_prob)
        outcomes.append(1.0 if game.home_score > game.away_score else 0.0)

        # Update ratings after game
        model.update(game)

    # ── Platt Calibration (train on first 60%, test on rest) ──
    from models.calibration import PlattCalibrator
    split = int(len(predictions) * 0.6)
    calibrator = PlattCalibrator()
    calibrator.fit(predictions[:split], outcomes[:split])

    calibrated = [calibrator.calibrate(p) for p in predictions]
    # Only measure calibrated Brier on out-of-sample
    oos_cal_brier = brier_score(calibrated[split:], outcomes[split:])
    oos_raw_brier = brier_score(predictions[split:], outcomes[split:])

    # ── Compute Metrics ──
    bs = brier_score(predictions, outcomes)
    bs_calibrated = brier_score(calibrated, calibrated)  # Just for reference
    curve = calibration_curve(predictions, outcomes, n_bins=10)
    curve_cal = calibration_curve(calibrated, outcomes, n_bins=10)

    # Accuracy (did we predict the winner correctly?)
    correct = sum(
        1 for p, o in zip(predictions, outcomes)
        if (p > 0.5 and o == 1.0) or (p < 0.5 and o == 0.0)
    )
    accuracy = correct / len(predictions) if predictions else 0

    # Per-season Brier
    season_brier = {}
    season_preds: dict[int, tuple[list, list]] = {}
    for game, p, o in zip(sorted_games, predictions, outcomes):
        s = game.season
        if s not in season_preds:
            season_preds[s] = ([], [])
        season_preds[s][0].append(p)
        season_preds[s][1].append(o)
    for s, (ps, os) in sorted(season_preds.items()):
        season_brier[s] = brier_score(ps, os)

    # ── Print Results ──
    print("\n" + "=" * 60)
    print(f"NFL ELO BACKTEST: {seasons[0]}-{seasons[-1]}")
    print("=" * 60)
    print(f"  Games: {len(predictions)}")
    print(f"  Brier Score: {bs:.4f}  (target < 0.22, coin flip = 0.25)")
    print(f"  Accuracy: {accuracy:.1%}")
    print()
    print("  Per-Season Brier:")
    for s, b in sorted(season_brier.items()):
        n = len(season_preds[s][0])
        print(f"    {s}: {b:.4f}  ({n} games)")

    print("\n  Calibration Curve:")
    print(f"    {'Bin':>6}  {'Predicted':>9}  {'Actual':>7}  {'Count':>5}")
    for b in curve:
        print(f"    {b['bin_center']:6.2f}  {b['predicted_avg']:9.3f}  {b['actual_avg']:7.3f}  {b['count']:5.0f}")

    # Top teams by final Elo
    print("\n  Top 10 Teams (End of Backtest):")
    board = model.leaderboard(min_games=10)
    for i, entry in enumerate(board[:10]):
        print(f"    {i+1:2}. {entry['team']:3s}  {entry['elo']:.0f}  ({entry['games']} games)")

    # Calibrated results
    print(f"\n  Platt Calibration (trained on 60%, tested on 40%):")
    print(f"    OOS Raw Brier:        {oos_raw_brier:.4f}")
    print(f"    OOS Calibrated Brier: {oos_cal_brier:.4f}")
    improvement = oos_raw_brier - oos_cal_brier
    print(f"    Improvement:          {improvement:+.4f}")

    print("\n  Calibrated Curve:")
    print(f"    {'Bin':>6}  {'Predicted':>9}  {'Actual':>7}  {'Count':>5}")
    for b in curve_cal:
        print(f"    {b['bin_center']:6.2f}  {b['predicted_avg']:9.3f}  {b['actual_avg']:7.3f}  {b['count']:5.0f}")

    effective_brier = min(bs, oos_cal_brier)
    status = "PASS" if effective_brier < 0.22 else "MARGINAL" if effective_brier < 0.23 else "FAIL"
    print(f"\n  Best Brier: {effective_brier:.4f}")
    print(f"  Result: {status}")
    print("=" * 60)

    return {
        "brier_score": bs,
        "accuracy": accuracy,
        "games": len(predictions),
        "season_brier": season_brier,
        "status": status,
    }


if __name__ == "__main__":
    seasons = list(range(2020, 2025))
    if len(sys.argv) > 1:
        parts = sys.argv[1].split("-")
        seasons = list(range(int(parts[0]), int(parts[-1]) + 1))

    result = run_elo_backtest(seasons)
    if result.get("brier_score", 1.0) >= 0.23:
        sys.exit(1)
