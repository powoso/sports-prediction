"""SQLAlchemy ORM table definitions for sports prediction data."""

from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    Numeric,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


# ── Teams ──────────────────────────────────────────────────


class DBTeam(Base):
    __tablename__ = "teams"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String(3))  # nfl, nba, mlb
    abbreviation: Mapped[str] = mapped_column(String(5))
    name: Mapped[str] = mapped_column(String(100))
    conference: Mapped[str] = mapped_column(String(20), default="")
    division: Mapped[str] = mapped_column(String(30), default="")
    stadium_id: Mapped[str | None] = mapped_column(String(50))

    __table_args__ = (
        Index("ix_teams_sport_abbr", "sport", "abbreviation", unique=True),
    )


# ── Games ──────────────────────────────────────────────────


class DBGame(Base):
    __tablename__ = "games"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    sport: Mapped[str] = mapped_column(String(3))
    season: Mapped[str] = mapped_column(String(10))  # "2024" or "2024-25"
    week: Mapped[int | None] = mapped_column(Integer)  # NFL week, NULL for NBA/MLB
    game_number: Mapped[int | None] = mapped_column(Integer)  # NBA/MLB game of season
    game_date: Mapped[datetime] = mapped_column(DateTime, index=True)
    home_team: Mapped[str] = mapped_column(String(5))
    away_team: Mapped[str] = mapped_column(String(5))
    home_score: Mapped[int | None] = mapped_column(Integer)
    away_score: Mapped[int | None] = mapped_column(Integer)
    is_playoff: Mapped[bool] = mapped_column(Boolean, default=False)
    is_completed: Mapped[bool] = mapped_column(Boolean, default=False)
    venue: Mapped[str] = mapped_column(String(100), default="")
    venue_type: Mapped[str] = mapped_column(String(20), default="outdoor")
    weather_json: Mapped[dict | None] = mapped_column(JSON)

    __table_args__ = (
        Index("ix_games_sport_season", "sport", "season"),
        Index("ix_games_teams", "home_team", "away_team"),
    )


# ── Team Season Stats ─────────────────────────────────────


class DBTeamSeasonStat(Base):
    __tablename__ = "team_season_stats"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team: Mapped[str] = mapped_column(String(5))
    sport: Mapped[str] = mapped_column(String(3))
    season: Mapped[str] = mapped_column(String(10))
    stat_type: Mapped[str] = mapped_column(String(50))  # e.g. "off_epa_per_play"
    value: Mapped[float] = mapped_column(Float)
    games_played: Mapped[int] = mapped_column(Integer, default=0)
    through_week: Mapped[int | None] = mapped_column(Integer)
    updated_at: Mapped[datetime] = mapped_column(DateTime)

    __table_args__ = (
        Index("ix_stats_team_season", "team", "sport", "season", "stat_type"),
    )


# ── Elo Ratings ───────────────────────────────────────────


class DBEloRating(Base):
    __tablename__ = "elo_ratings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team: Mapped[str] = mapped_column(String(5))
    sport: Mapped[str] = mapped_column(String(3))
    elo_type: Mapped[str] = mapped_column(String(20))  # "unified" or conference
    rating: Mapped[float] = mapped_column(Float)
    games_count: Mapped[int] = mapped_column(Integer, default=0)

    __table_args__ = (
        Index("ix_elo_team_sport_type", "team", "sport", "elo_type", unique=True),
    )


class DBEloHistory(Base):
    __tablename__ = "elo_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    team: Mapped[str] = mapped_column(String(5))
    game_id: Mapped[str] = mapped_column(String(64), index=True)
    sport: Mapped[str] = mapped_column(String(3))
    elo_type: Mapped[str] = mapped_column(String(20))
    elo_before: Mapped[float] = mapped_column(Float)
    elo_after: Mapped[float] = mapped_column(Float)
    game_date: Mapped[datetime] = mapped_column(DateTime)

    __table_args__ = (
        Index("ix_elo_history_team_type", "team", "sport", "elo_type"),
    )


# ── Predictions ───────────────────────────────────────────


class DBPrediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[str] = mapped_column(String(64), index=True)
    sport: Mapped[str] = mapped_column(String(3))
    model_name: Mapped[str] = mapped_column(String(50))
    home_win_prob: Mapped[float] = mapped_column(Float)
    away_win_prob: Mapped[float] = mapped_column(Float)
    predicted_total: Mapped[float | None] = mapped_column(Float)
    predicted_spread: Mapped[float | None] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    features_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)


# ── Market Prices ─────────────────────────────────────────


class DBMarketPrice(Base):
    __tablename__ = "market_prices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[str | None] = mapped_column(String(64), index=True)
    platform: Mapped[str] = mapped_column(String(20))  # kalshi, polymarket
    market_id: Mapped[str] = mapped_column(String(256))
    market_type: Mapped[str] = mapped_column(String(30))
    contract_title: Mapped[str] = mapped_column(Text)
    yes_price: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float, default=0)
    captured_at: Mapped[datetime] = mapped_column(DateTime, index=True)

    __table_args__ = (
        Index("ix_market_prices_platform_id", "platform", "market_id"),
    )


# ── Vegas Lines ───────────────────────────────────────────


class DBVegasLine(Base):
    __tablename__ = "vegas_lines"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(50))
    spread: Mapped[float | None] = mapped_column(Float)
    total: Mapped[float | None] = mapped_column(Float)
    home_ml: Mapped[int | None] = mapped_column(Integer)
    away_ml: Mapped[int | None] = mapped_column(Integer)
    captured_at: Mapped[datetime] = mapped_column(DateTime)


# ── Edges ─────────────────────────────────────────────────


class DBEdge(Base):
    __tablename__ = "edges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[int] = mapped_column(Integer, index=True)
    market_price_id: Mapped[int | None] = mapped_column(Integer)
    game_id: Mapped[str] = mapped_column(String(64), index=True)
    model_prob: Mapped[float] = mapped_column(Float)
    market_prob: Mapped[float] = mapped_column(Float)
    edge: Mapped[float] = mapped_column(Float)
    edge_type: Mapped[str] = mapped_column(String(20))
    sport: Mapped[str] = mapped_column(String(3))
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)
