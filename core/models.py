"""Sport-specific data models.

These dataclasses represent the domain objects for the prediction system.
For trading-related models (Signal, Order, Position), we bridge to
prediction_market_trader's canonical models via bridge/trader_bridge.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from core.enums import EdgeType, MarketType, Platform, Sport, VenueType
from core.types import FeatureDict, Probability, TeamAbbr


# ── Teams ──────────────────────────────────────────────────


@dataclass
class Team:
    abbreviation: TeamAbbr
    name: str
    sport: Sport
    conference: str
    division: str
    stadium_id: str | None = None


# ── Games ──────────────────────────────────────────────────


@dataclass
class Game:
    game_id: str
    sport: Sport
    season: int | str
    week: int | None  # NFL week; None for NBA/MLB
    game_date: datetime
    home_team: TeamAbbr
    away_team: TeamAbbr
    home_score: int | None = None
    away_score: int | None = None
    is_playoff: bool = False
    is_completed: bool = False
    venue: str = ""
    venue_type: VenueType = VenueType.OUTDOOR
    weather: GameWeather | None = None


@dataclass
class GameWeather:
    temperature_f: float | None = None
    wind_speed_mph: float | None = None
    wind_direction: str | None = None
    precipitation_prob: float | None = None
    condition: str | None = None


# ── Predictions ────────────────────────────────────────────


@dataclass
class Prediction:
    """Output from any sport model — a calibrated win probability."""
    game_id: str
    sport: Sport
    model_name: str
    home_win_prob: Probability
    away_win_prob: Probability
    predicted_total: float | None = None
    predicted_spread: float | None = None
    confidence: float = 0.5
    features: FeatureDict = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def expected_home_margin(self) -> float | None:
        if self.predicted_spread is not None:
            return -self.predicted_spread  # negative spread = home favored
        return None


# ── Market Prices ──────────────────────────────────────────


@dataclass
class MarketPrice:
    """A snapshot of a prediction market contract price."""
    game_id: str | None
    platform: Platform
    market_id: str
    market_type: MarketType
    contract_title: str
    yes_price: float  # 0.0-1.0
    volume: float = 0.0
    captured_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class VegasLine:
    """A sportsbook line for a game."""
    game_id: str
    source: str
    spread: float | None = None  # Negative = home favored
    total: float | None = None
    home_ml: int | None = None   # American odds
    away_ml: int | None = None
    captured_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def implied_home_prob(self) -> float | None:
        """Convert moneyline to implied probability (no-vig removal)."""
        if self.home_ml is None or self.away_ml is None:
            return None
        home_imp = _ml_to_prob(self.home_ml)
        away_imp = _ml_to_prob(self.away_ml)
        # Remove vig via normalization
        total = home_imp + away_imp
        return home_imp / total if total > 0 else None


# ── Edges ──────────────────────────────────────────────────


@dataclass
class Edge:
    """A detected edge between model prediction and market price."""
    prediction: Prediction
    market_price: MarketPrice
    model_prob: Probability
    market_prob: Probability
    edge: float  # model_prob - market_prob (positive = we think YES is underpriced)
    edge_type: EdgeType
    sport: Sport
    vegas_line: VegasLine | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def abs_edge(self) -> float:
        return abs(self.edge)


# ── Elo ────────────────────────────────────────────────────


@dataclass
class EloRating:
    team: TeamAbbr
    sport: Sport
    elo_type: str  # "unified" or conference/division
    rating: float
    games_count: int = 0


@dataclass
class EloSnapshot:
    team: TeamAbbr
    game_id: str
    elo_type: str
    elo_before: float
    elo_after: float
    game_date: datetime


# ── Season Simulation ──────────────────────────────────────


@dataclass
class SeasonSimResult:
    """Aggregated results from Monte Carlo season simulation."""
    team: TeamAbbr
    sport: Sport
    season: int | str
    simulations: int
    avg_wins: float
    win_distribution: dict[int, float]  # {wins: probability}
    playoff_prob: Probability
    division_winner_prob: Probability
    conference_winner_prob: Probability
    champion_prob: Probability


# ── Helpers ────────────────────────────────────────────────


def _ml_to_prob(ml: int) -> float:
    """Convert American moneyline odds to implied probability."""
    if ml > 0:
        return 100.0 / (ml + 100.0)
    else:
        return abs(ml) / (abs(ml) + 100.0)
