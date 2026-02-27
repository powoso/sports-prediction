"""Monte Carlo season simulation.

Simulates remaining games 10,000+ times using game-level win probabilities
to produce distributions for:
- Final win totals
- Playoff probabilities
- Division/conference/championship odds

This is where game-level models become season-level predictions that
can be compared against futures markets on Kalshi/Polymarket.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from config.settings import settings
from core.enums import Sport
from core.models import Game, Prediction, SeasonSimResult
from core.types import Probability, TeamAbbr
from models.base import BaseSportModel


# Playoff structure by sport
NFL_PLAYOFF_SPOTS_PER_CONFERENCE = 7
NBA_PLAYOFF_SPOTS_PER_CONFERENCE = 8  # Play-in makes it 10, but top 6 are guaranteed
MLB_PLAYOFF_SPOTS_PER_LEAGUE = 6


class SeasonSimulator:
    """Monte Carlo season simulation engine."""

    def __init__(
        self,
        model: BaseSportModel,
        sport: str = "nfl",
        n_simulations: int | None = None,
    ):
        self.model = model
        self.sport = sport
        self.n_sims = n_simulations or settings.mc_iterations

    def simulate_season(
        self,
        completed_games: list[Game],
        remaining_games: list[Game],
        division_map: dict[TeamAbbr, str] | None = None,
        conference_map: dict[TeamAbbr, str] | None = None,
    ) -> dict[TeamAbbr, SeasonSimResult]:
        """Run full Monte Carlo season simulation.

        Args:
            completed_games: Games already played (with scores).
            remaining_games: Games yet to be played.
            division_map: Team → division mapping (for division winner calc).
            conference_map: Team → conference mapping (for conference/playoff calc).

        Returns:
            Dict of {team: SeasonSimResult} with win distributions and playoff probs.
        """
        # Compute actual wins from completed games
        actual_wins: dict[TeamAbbr, int] = {}
        actual_losses: dict[TeamAbbr, int] = {}
        all_teams: set[TeamAbbr] = set()

        for g in completed_games:
            if not g.is_completed or g.home_score is None or g.away_score is None:
                continue
            all_teams.add(g.home_team)
            all_teams.add(g.away_team)
            if g.home_score > g.away_score:
                actual_wins[g.home_team] = actual_wins.get(g.home_team, 0) + 1
                actual_losses[g.away_team] = actual_losses.get(g.away_team, 0) + 1
            elif g.away_score > g.home_score:
                actual_wins[g.away_team] = actual_wins.get(g.away_team, 0) + 1
                actual_losses[g.home_team] = actual_losses.get(g.home_team, 0) + 1

        for g in remaining_games:
            all_teams.add(g.home_team)
            all_teams.add(g.away_team)

        # Pre-compute win probabilities for remaining games
        game_probs: list[tuple[Game, float]] = []
        for game in remaining_games:
            try:
                pred = self.model.predict(game)
                game_probs.append((game, pred.home_win_prob))
            except Exception:
                game_probs.append((game, 0.5))  # Default to coin flip

        # Run simulations
        rng = np.random.default_rng()
        sim_wins: dict[TeamAbbr, list[int]] = {t: [] for t in all_teams}

        for _ in range(self.n_sims):
            # Start with actual wins
            sim_w = {t: actual_wins.get(t, 0) for t in all_teams}

            # Simulate remaining games
            randoms = rng.random(len(game_probs))
            for i, (game, home_prob) in enumerate(game_probs):
                if randoms[i] < home_prob:
                    sim_w[game.home_team] = sim_w.get(game.home_team, 0) + 1
                else:
                    sim_w[game.away_team] = sim_w.get(game.away_team, 0) + 1

            for t in all_teams:
                sim_wins[t].append(sim_w.get(t, 0))

        # Compute results
        results: dict[TeamAbbr, SeasonSimResult] = {}
        for team in all_teams:
            wins_array = np.array(sim_wins[team])
            win_counts = Counter(sim_wins[team])
            total_sims = len(sim_wins[team])

            # Win distribution
            win_dist = {w: c / total_sims for w, c in sorted(win_counts.items())}

            # Playoff probability (simplified: top N teams by wins in each conference)
            playoff_prob = self._compute_playoff_prob(
                team, sim_wins, conference_map, division_map
            )

            results[team] = SeasonSimResult(
                team=team,
                sport=Sport(self.sport),
                season=remaining_games[0].season if remaining_games else 0,
                simulations=self.n_sims,
                avg_wins=float(wins_array.mean()),
                win_distribution=win_dist,
                playoff_prob=playoff_prob,
                division_winner_prob=self._compute_division_winner_prob(
                    team, sim_wins, division_map
                ),
                conference_winner_prob=0.0,  # Would need playoff sim
                champion_prob=0.0,  # Would need playoff sim
            )

        return results

    def _compute_playoff_prob(
        self,
        team: TeamAbbr,
        sim_wins: dict[TeamAbbr, list[int]],
        conference_map: dict[TeamAbbr, str] | None,
        division_map: dict[TeamAbbr, str] | None,
    ) -> float:
        """Estimate playoff probability from simulation results."""
        if conference_map is None:
            return 0.0

        conf = conference_map.get(team)
        if conf is None:
            return 0.0

        conf_teams = [t for t, c in conference_map.items() if c == conf]
        spots = {
            "nfl": NFL_PLAYOFF_SPOTS_PER_CONFERENCE,
            "nba": NBA_PLAYOFF_SPOTS_PER_CONFERENCE,
            "mlb": MLB_PLAYOFF_SPOTS_PER_LEAGUE,
        }.get(self.sport, 7)

        # For each simulation, check if team is in top N of conference
        made_playoffs = 0
        n_sims = len(sim_wins.get(team, []))
        if n_sims == 0:
            return 0.0

        for i in range(n_sims):
            conf_records = [(t, sim_wins[t][i]) for t in conf_teams if t in sim_wins]
            conf_records.sort(key=lambda x: x[1], reverse=True)
            top_teams = {t for t, _ in conf_records[:spots]}
            if team in top_teams:
                made_playoffs += 1

        return made_playoffs / n_sims

    def _compute_division_winner_prob(
        self,
        team: TeamAbbr,
        sim_wins: dict[TeamAbbr, list[int]],
        division_map: dict[TeamAbbr, str] | None,
    ) -> float:
        """Estimate division winner probability."""
        if division_map is None:
            return 0.0

        div = division_map.get(team)
        if div is None:
            return 0.0

        div_teams = [t for t, d in division_map.items() if d == div]
        if not div_teams:
            return 0.0

        won_division = 0
        n_sims = len(sim_wins.get(team, []))
        if n_sims == 0:
            return 0.0

        for i in range(n_sims):
            div_records = [(t, sim_wins[t][i]) for t in div_teams if t in sim_wins]
            div_records.sort(key=lambda x: x[1], reverse=True)
            if div_records and div_records[0][0] == team:
                won_division += 1

        return won_division / n_sims
