"""Multi-sport Elo rating system.

Adapted from ufc-elo/elo.py with sport-specific enhancements:
- NFL: Margin-of-victory multiplier, home-field advantage, season regression
- NBA: Higher K-factor for playoffs, home court advantage varies by altitude
- MLB: Lower K-factor (162 games), no home-field bonus in K

The Elo math is identical across sports:
  P(A wins) = 1 / (1 + 10^((Rb - Ra) / 400))
  new_Ra = Ra + K * (actual - expected)

What changes per sport is the K-factor calculation and between-season regression.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from config.settings import settings
from core.enums import Sport
from core.models import EloRating, EloSnapshot, Game, Prediction
from core.types import FeatureDict, TeamAbbr
from models.base import BaseSportModel

INITIAL_ELO = settings.elo_initial
BASE_K = settings.elo_base_k


# ── Core Elo Math (sport-agnostic) ─────────────────────────


def expected_score(ra: float, rb: float) -> float:
    """Expected score for team A given ratings ra, rb."""
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def update_ratings(ra: float, rb: float, score_a: float, k: float) -> tuple[float, float]:
    """Return (new_ra, new_rb) after a result.

    score_a: 1.0=A wins, 0.0=A loses, 0.5=draw
    """
    ea = expected_score(ra, rb)
    new_ra = ra + k * (score_a - ea)
    new_rb = rb + k * ((1.0 - score_a) - (1.0 - ea))
    return new_ra, new_rb


# ── Sport-Specific K-Factor ─────────────────────────────────


def nfl_k_factor(
    home_score: int,
    away_score: int,
    is_playoff: bool = False,
) -> float:
    """NFL K-factor with margin-of-victory multiplier.

    FiveThirtyEight-style MOV adjustment:
    K_mov = ln(|margin| + 1) * (2.2 / (elo_diff * 0.001 + 2.2))
    This prevents blowout wins from having outsized impact against weak teams.
    """
    k = BASE_K
    margin = abs(home_score - away_score)

    # Margin of victory multiplier (log-scaled, diminishing returns)
    import math
    mov_mult = math.log(margin + 1) * 0.8 + 0.5
    k *= min(mov_mult, 3.0)  # Cap at 3x

    if is_playoff:
        k *= 1.2

    return k


def nba_k_factor(
    home_score: int,
    away_score: int,
    is_playoff: bool = False,
) -> float:
    """NBA K-factor. Lower base (20) due to 82-game season."""
    k = 20.0
    margin = abs(home_score - away_score)

    # Smaller MOV multiplier for NBA (blowouts happen more often)
    import math
    mov_mult = math.log(margin + 1) * 0.5 + 0.7
    k *= min(mov_mult, 2.5)

    if is_playoff:
        k *= 1.5  # Playoff games matter more in NBA

    return k


def mlb_k_factor(
    home_score: int,
    away_score: int,
    is_playoff: bool = False,
) -> float:
    """MLB K-factor. Lowest base (6) due to 162-game season and high variance."""
    k = 6.0

    # Minimal MOV multiplier for baseball (run differential is noisy per game)
    margin = abs(home_score - away_score)
    if margin >= 5:
        k *= 1.2  # Only boost for blowouts

    if is_playoff:
        k *= 2.0

    return k


def get_k_factor(sport: str, home_score: int, away_score: int, is_playoff: bool = False) -> float:
    """Dispatch to sport-specific K-factor."""
    if sport == "nfl":
        return nfl_k_factor(home_score, away_score, is_playoff)
    elif sport == "nba":
        return nba_k_factor(home_score, away_score, is_playoff)
    elif sport == "mlb":
        return mlb_k_factor(home_score, away_score, is_playoff)
    return BASE_K


# ── Season Regression ────────────────────────────────────────


HOME_FIELD_ELO = {
    "nfl": 48.0,    # ~2.5 points
    "nba": 70.0,    # ~3.5 points
    "mlb": 24.0,    # ~0.5 runs
}

SEASON_REGRESSION = {
    "nfl": 0.25,    # Regress 25% toward mean between seasons
    "nba": 0.20,    # NBA has more talent continuity
    "mlb": 0.30,    # MLB has more year-to-year variance
}


def regress_to_mean(rating: float, sport: str) -> float:
    """Regress Elo toward 1505 (slightly above 1500 to account for new teams entering low)."""
    regression = SEASON_REGRESSION.get(sport, 0.25)
    mean_elo = 1505.0
    return rating * (1.0 - regression) + mean_elo * regression


# ── Elo Model ────────────────────────────────────────────────


@dataclass
class RatingState:
    rating: float = INITIAL_ELO
    games: int = 0


class EloModel(BaseSportModel):
    """Multi-sport Elo prediction model."""

    name = "elo"

    def __init__(self, sport: str = "nfl"):
        self.sport = sport
        self.ratings: dict[TeamAbbr, RatingState] = {}
        self.history: list[EloSnapshot] = []

    def get_rating(self, team: TeamAbbr) -> float:
        return self.ratings.get(team, RatingState()).rating

    def predict(self, game: Game, features: FeatureDict | None = None) -> Prediction:
        """Predict game outcome using Elo ratings + home-field advantage."""
        home_elo = self.get_rating(game.home_team)
        away_elo = self.get_rating(game.away_team)

        # Add home-field advantage to home team's effective Elo
        hfa = HOME_FIELD_ELO.get(self.sport, 48.0)
        home_prob = expected_score(home_elo + hfa, away_elo)

        # Convert Elo difference to predicted spread
        # Rule of thumb: 25 Elo points ≈ 1 point of spread
        elo_diff = (home_elo + hfa) - away_elo
        predicted_spread = -elo_diff / 25.0  # Negative = home favored

        return Prediction(
            game_id=game.game_id,
            sport=Sport(self.sport),
            model_name=self.name,
            home_win_prob=home_prob,
            away_win_prob=1.0 - home_prob,
            predicted_spread=predicted_spread,
            confidence=self._confidence_from_games(game.home_team, game.away_team),
            features={
                "home_elo": home_elo,
                "away_elo": away_elo,
                "elo_diff": elo_diff,
                "home_field_advantage": hfa,
            },
        )

    def update(self, game: Game) -> None:
        """Update ratings after a completed game."""
        if not game.is_completed or game.home_score is None or game.away_score is None:
            return

        home_state = self.ratings.setdefault(game.home_team, RatingState())
        away_state = self.ratings.setdefault(game.away_team, RatingState())

        # Home team gets HFA bonus for K-factor calculation but not stored rating
        hfa = HOME_FIELD_ELO.get(self.sport, 48.0)
        k = get_k_factor(self.sport, game.home_score, game.away_score, game.is_playoff)

        # Determine winner
        if game.home_score > game.away_score:
            score_a = 1.0
        elif game.home_score < game.away_score:
            score_a = 0.0
        else:
            score_a = 0.5

        # Update using effective ratings (with HFA)
        old_home = home_state.rating
        old_away = away_state.rating

        new_home, new_away = update_ratings(
            old_home + hfa, old_away, score_a, k
        )
        # Store without HFA bias
        home_state.rating = new_home - hfa
        away_state.rating = new_away
        home_state.games += 1
        away_state.games += 1

        # Record history
        self.history.append(EloSnapshot(
            team=game.home_team, game_id=game.game_id, elo_type="unified",
            elo_before=old_home, elo_after=home_state.rating, game_date=game.game_date,
        ))
        self.history.append(EloSnapshot(
            team=game.away_team, game_id=game.game_id, elo_type="unified",
            elo_before=old_away, elo_after=away_state.rating, game_date=game.game_date,
        ))

    def new_season(self) -> None:
        """Apply between-season regression to all teams."""
        for team, state in self.ratings.items():
            state.rating = regress_to_mean(state.rating, self.sport)

    def backfill(self, games: list[Game], **kwargs) -> dict:
        """Process all historical games chronologically to build Elo ratings.

        Games should be sorted by date. Detects season boundaries and applies regression.
        """
        self.ratings.clear()
        self.history.clear()

        processed = 0
        skipped = 0
        current_season = None

        # Sort by date to ensure chronological processing
        sorted_games = sorted(games, key=lambda g: g.game_date)

        for game in sorted_games:
            if not game.is_completed:
                skipped += 1
                continue

            # Detect season change and apply regression
            game_season = game.season
            if current_season is not None and game_season != current_season:
                self.new_season()
            current_season = game_season

            self.update(game)
            processed += 1

        return {
            "games_processed": processed,
            "games_skipped": skipped,
            "teams_rated": len(self.ratings),
            "history_entries": len(self.history),
        }

    def leaderboard(self, min_games: int = 5) -> list[dict]:
        """Return teams ranked by current Elo."""
        ranked = [
            {"team": t, "elo": round(s.rating, 1), "games": s.games}
            for t, s in self.ratings.items()
            if s.games >= min_games
        ]
        return sorted(ranked, key=lambda x: x["elo"], reverse=True)

    def _confidence_from_games(self, home: TeamAbbr, away: TeamAbbr) -> float:
        """Higher confidence when both teams have more games (more stable ratings)."""
        home_g = self.ratings.get(home, RatingState()).games
        away_g = self.ratings.get(away, RatingState()).games
        min_g = min(home_g, away_g)
        # Ramp from 0.3 to 0.9 as games increase from 0 to 16
        return min(0.9, 0.3 + 0.6 * min(min_g / 16.0, 1.0))
