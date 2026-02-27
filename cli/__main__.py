"""CLI entry point for sports prediction system.

Usage:
    sports collect nfl --season 2024
    sports collect nba --season 2024-25
    sports features nfl --season 2024 --week 12
    sports predict nfl --season 2024 --week 12
    sports scan
    sports backtest nfl --seasons 2020-2024
    sports simulate nfl --season 2025
    sports elo nfl --leaderboard
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import click
import structlog
from rich.console import Console
from rich.table import Table

logger = structlog.get_logger()
console = Console()


@click.group()
def cli():
    """Sports Prediction Market System."""
    pass


# ── Collect ────────────────────────────────────────────────


@cli.command()
@click.argument("sport", type=click.Choice(["nfl", "nba", "mlb"]))
@click.option("--season", required=True, help="Season to collect (e.g., 2024 or 2024-25)")
def collect(sport: str, season: str):
    """Collect data for a sport and season."""
    console.print(f"[bold]Collecting {sport.upper()} data for {season}...[/bold]")

    if sport == "nfl":
        _collect_nfl(int(season))
    elif sport == "nba":
        _collect_nba(season)
    elif sport == "mlb":
        _collect_mlb(int(season))


def _collect_nfl(season: int):
    from collectors.nfl.pbp import NFLPlayByPlayCollector
    from collectors.nfl.schedules import NFLScheduleCollector

    pbp_collector = NFLPlayByPlayCollector()
    pbp = pbp_collector.collect(season)
    console.print(f"  Play-by-play: {len(pbp):,} plays loaded")

    sched_collector = NFLScheduleCollector()
    games = sched_collector.collect(season)
    console.print(f"  Schedule: {len(games)} games loaded")

    completed = sum(1 for g in games if g.is_completed)
    console.print(f"  Completed: {completed}, Remaining: {len(games) - completed}")


def _collect_nba(season: str):
    from collectors.nba.game_logs import NBAGameLogCollector

    collector = NBAGameLogCollector()
    games = collector.collect(season)
    console.print(f"  Game logs: {len(games)} games loaded")


def _collect_mlb(season: int):
    from collectors.mlb.statcast import MLBStatcastCollector

    collector = MLBStatcastCollector()
    data = collector.collect(season)
    console.print(f"  Statcast: {len(data):,} pitches loaded" if hasattr(data, '__len__') else "  Statcast data loaded")


# ── Features ───────────────────────────────────────────────


@cli.command()
@click.argument("sport", type=click.Choice(["nfl", "nba", "mlb"]))
@click.option("--season", required=True)
@click.option("--week", type=int, default=None, help="Through week (NFL only)")
def features(sport: str, season: str, week: int | None):
    """Compute features for a sport."""
    console.print(f"[bold]Computing {sport.upper()} features for {season}...[/bold]")

    if sport == "nfl":
        _nfl_features(int(season), week)
    elif sport == "nba":
        _nba_features(season)


def _nfl_features(season: int, week: int | None):
    from collectors.nfl.pbp import NFLPlayByPlayCollector
    from features.nfl.efficiency import NFLEfficiencyEngine

    pbp = NFLPlayByPlayCollector().collect(season)
    engine = NFLEfficiencyEngine(pbp)

    all_teams = engine.compute_all_teams(season, through_week=week)
    adjusted = engine.compute_adjusted_efficiency(season, through_week=week)

    table = Table(title=f"NFL EPA Rankings - {season}" + (f" Week {week}" if week else ""))
    table.add_column("Team", style="bold")
    table.add_column("Off EPA/Play", justify="right")
    table.add_column("Def EPA/Play", justify="right")
    table.add_column("Net EPA", justify="right")
    table.add_column("Adj Net EPA", justify="right")
    table.add_column("Success Rate", justify="right")

    ranked = sorted(all_teams.items(), key=lambda x: x[1].get("net_epa_per_play", 0), reverse=True)
    for team, feats in ranked:
        adj = adjusted.get(team, {})
        table.add_row(
            team,
            f"{feats.get('off_epa_per_play', 0):.3f}",
            f"{feats.get('def_epa_per_play', 0):.3f}",
            f"{feats.get('net_epa_per_play', 0):.3f}",
            f"{adj.get('adj_net_epa', 0):.3f}",
            f"{feats.get('success_rate', 0):.1%}",
        )

    console.print(table)


def _nba_features(season: str):
    from collectors.nba.game_logs import NBAAdvancedStatsCollector
    from features.nba.ratings import NBARatingsEngine

    stats = NBAAdvancedStatsCollector().collect(season)
    engine = NBARatingsEngine(stats)

    table = Table(title=f"NBA Net Rating Rankings - {season}")
    table.add_column("Team", style="bold")
    table.add_column("OffRtg", justify="right")
    table.add_column("DefRtg", justify="right")
    table.add_column("NetRtg", justify="right")
    table.add_column("Pace", justify="right")
    table.add_column("eFG%", justify="right")

    if stats is not None and not stats.empty:
        for _, row in stats.sort_values("NET_RATING", ascending=False).iterrows():
            table.add_row(
                str(row.get("TEAM_ABBREVIATION", "")),
                f"{row.get('OFF_RATING', 0):.1f}",
                f"{row.get('DEF_RATING', 0):.1f}",
                f"{row.get('NET_RATING', 0):.1f}",
                f"{row.get('PACE', 0):.1f}",
                f"{row.get('EFG_PCT', 0):.1%}",
            )

    console.print(table)


# ── Predict ────────────────────────────────────────────────


@cli.command()
@click.argument("sport", type=click.Choice(["nfl", "nba", "mlb"]))
@click.option("--season", required=True)
@click.option("--week", type=int, default=None)
def predict(sport: str, season: str, week: int | None):
    """Generate predictions for upcoming games."""
    console.print(f"[bold]Generating {sport.upper()} predictions...[/bold]")

    if sport == "nfl":
        _nfl_predict(int(season), week)


def _nfl_predict(season: int, week: int | None):
    from collectors.nfl.pbp import NFLPlayByPlayCollector
    from collectors.nfl.schedules import NFLScheduleCollector
    from features.nfl.efficiency import NFLEfficiencyEngine
    from models.efficiency import EfficiencyModel
    from models.elo import EloModel
    from models.ensemble import EnsemblePredictor

    # Load data
    pbp = NFLPlayByPlayCollector().collect(season)
    games = NFLScheduleCollector().collect(season)

    # Build Elo from completed games
    completed = [g for g in games if g.is_completed]
    remaining = [g for g in games if not g.is_completed]
    if week:
        remaining = [g for g in games if g.week == week and not g.is_completed]

    elo = EloModel(sport="nfl")
    elo.backfill(completed)

    # Build efficiency model
    eff_engine = NFLEfficiencyEngine(pbp)
    prev_week = (week - 1) if week else None
    team_features = eff_engine.compute_all_teams(season, through_week=prev_week)

    eff_model = EfficiencyModel(sport="nfl")
    eff_model.set_team_features(team_features)

    # Ensemble
    ensemble = EnsemblePredictor([elo, eff_model], sport="nfl")

    table = Table(title=f"NFL Predictions - {season}" + (f" Week {week}" if week else ""))
    table.add_column("Game", style="bold")
    table.add_column("Home Win%", justify="right")
    table.add_column("Away Win%", justify="right")
    table.add_column("Spread", justify="right")
    table.add_column("Confidence", justify="right")

    for game in remaining[:16]:  # Show up to 16 games
        pred = ensemble.predict(game)
        spread_str = f"{pred.predicted_spread:+.1f}" if pred.predicted_spread else "—"
        table.add_row(
            f"{game.away_team} @ {game.home_team}",
            f"{pred.home_win_prob:.1%}",
            f"{pred.away_win_prob:.1%}",
            spread_str,
            f"{pred.confidence:.2f}",
        )

    console.print(table)


# ── Scan ───────────────────────────────────────────────────


@cli.command()
@click.option("--sport", type=click.Choice(["nfl", "nba", "mlb", "all"]), default="all")
def scan(sport: str):
    """Scan for edges across prediction markets."""
    console.print("[bold]Scanning for edges...[/bold]")
    console.print("(Market price fetching requires API access)")
    # Full implementation would:
    # 1. Generate predictions for all upcoming games
    # 2. Fetch current Kalshi + Polymarket prices
    # 3. Run EdgeScanner to find discrepancies
    # 4. Display edges sorted by magnitude


# ── Elo ────────────────────────────────────────────────────


@cli.command()
@click.argument("sport", type=click.Choice(["nfl", "nba", "mlb"]))
@click.option("--seasons", default="2020-2025", help="Season range (e.g., 2020-2025)")
def elo(sport: str, seasons: str):
    """Display Elo ratings and leaderboard."""
    start, end = map(int, seasons.split("-"))
    season_list = list(range(start, end + 1))

    console.print(f"[bold]Building {sport.upper()} Elo from {start}-{end}...[/bold]")

    if sport == "nfl":
        from collectors.nfl.schedules import NFLScheduleCollector
        from models.elo import EloModel

        all_games = []
        collector = NFLScheduleCollector()
        for s in season_list:
            games = collector.collect(s)
            all_games.extend(games)

        model = EloModel(sport="nfl")
        result = model.backfill(all_games)
        console.print(f"  Processed {result['games_processed']} games, {result['teams_rated']} teams")

        table = Table(title=f"NFL Elo Rankings (through {end})")
        table.add_column("Rank", justify="right")
        table.add_column("Team", style="bold")
        table.add_column("Elo", justify="right")
        table.add_column("Games", justify="right")

        for i, entry in enumerate(model.leaderboard()):
            table.add_row(str(i + 1), entry["team"], f"{entry['elo']:.0f}", str(entry["games"]))

        console.print(table)


# ── Backtest ───────────────────────────────────────────────


@cli.command()
@click.argument("sport", type=click.Choice(["nfl", "nba", "mlb"]))
@click.option("--seasons", default="2020-2024", help="Season range")
def backtest(sport: str, seasons: str):
    """Backtest model accuracy against historical outcomes."""
    start, end = map(int, seasons.split("-"))
    console.print(f"[bold]Backtesting {sport.upper()} model ({start}-{end})...[/bold]")

    if sport == "nfl":
        from collectors.nfl.pbp import NFLPlayByPlayCollector
        from collectors.nfl.schedules import NFLScheduleCollector
        from features.nfl.efficiency import NFLEfficiencyEngine
        from models.calibration import brier_score, calibration_curve
        from models.efficiency import EfficiencyModel
        from models.elo import EloModel
        from models.ensemble import EnsemblePredictor

        # Load all data
        season_list = list(range(start, end + 1))
        all_games = []
        collector = NFLScheduleCollector()
        for s in season_list:
            all_games.extend(collector.collect(s))

        completed = [g for g in all_games if g.is_completed]

        # Build Elo
        elo = EloModel(sport="nfl")
        elo.backfill(completed)

        # Generate predictions for each completed game (using pre-game Elo)
        predictions = []
        outcomes = []

        # Rebuild Elo game by game for proper backtest
        backtest_elo = EloModel(sport="nfl")
        current_season = None

        for game in sorted(completed, key=lambda g: g.game_date):
            if current_season and game.season != current_season:
                backtest_elo.new_season()
            current_season = game.season

            # Predict BEFORE updating
            pred = backtest_elo.predict(game)
            predictions.append(pred.home_win_prob)
            outcomes.append(1.0 if game.home_score > game.away_score else 0.0)

            # Then update ratings
            backtest_elo.update(game)

        # Compute metrics
        bs = brier_score(predictions, outcomes)
        accuracy = sum(
            1 for p, o in zip(predictions, outcomes) if (p > 0.5 and o == 1.0) or (p < 0.5 and o == 0.0)
        ) / len(predictions)

        console.print(f"\n[bold]Backtest Results ({len(predictions)} games):[/bold]")
        console.print(f"  Brier Score: {bs:.4f} (coin flip: 0.2500)")
        console.print(f"  Accuracy: {accuracy:.1%}")
        console.print(f"  Improvement over coin flip: {(0.25 - bs) / 0.25:.1%}")

        # Calibration
        cal = calibration_curve(predictions, outcomes)
        table = Table(title="Calibration")
        table.add_column("Predicted", justify="right")
        table.add_column("Actual", justify="right")
        table.add_column("Count", justify="right")
        for c in cal:
            table.add_row(
                f"{c['predicted_avg']:.1%}",
                f"{c['actual_avg']:.1%}",
                f"{c['count']:.0f}",
            )
        console.print(table)


if __name__ == "__main__":
    cli()
