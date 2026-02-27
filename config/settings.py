"""Application settings with Pydantic validation."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    # ── Database ──────────────────────────────────────────────
    db_path: Path = Path("sports_prediction.db")

    # ── External APIs ─────────────────────────────────────────
    odds_api_key: str = ""
    kalshi_api_key: str = ""
    kalshi_private_key_path: str = ""

    # ── Execution ─────────────────────────────────────────────
    execution_mode: str = Field(default="paper", pattern="^(paper|live)$")

    # ── Edge Thresholds ───────────────────────────────────────
    nfl_min_edge: float = Field(default=0.05, ge=0.01, le=0.30)
    nba_min_edge: float = Field(default=0.05, ge=0.01, le=0.30)
    mlb_min_edge: float = Field(default=0.05, ge=0.01, le=0.30)

    # ── Kelly Sizing ──────────────────────────────────────────
    kelly_fraction: float = Field(default=0.25, ge=0.05, le=1.0)
    max_position_pct: float = Field(default=0.05, ge=0.01, le=0.25)
    min_bet_usd: float = Field(default=1.00, ge=0.01)

    # ── Risk Management ───────────────────────────────────────
    daily_loss_limit_usd: float = Field(default=500.0, ge=10.0)
    max_market_exposure_usd: float = Field(default=500.0, ge=10.0)
    max_portfolio_concentration: float = Field(default=0.20, ge=0.05, le=0.50)

    # ── Elo Parameters ────────────────────────────────────────
    elo_initial: float = 1500.0
    elo_base_k: float = 32.0
    elo_season_regression: float = Field(default=0.25, ge=0.0, le=1.0)
    elo_home_advantage: float = Field(default=48.0, ge=0.0, le=100.0)

    # ── NFL-Specific ──────────────────────────────────────────
    nfl_seasons_to_load: list[int] = Field(default_factory=lambda: list(range(2020, 2026)))
    nfl_epa_rolling_weeks: int = Field(default=8, ge=3, le=17)

    # ── NBA-Specific ──────────────────────────────────────────
    nba_seasons_to_load: list[str] = Field(
        default_factory=lambda: ["2023-24", "2024-25", "2025-26"]
    )
    nba_api_sleep_seconds: float = Field(default=2.0, ge=0.5, le=10.0)
    nba_rating_min_games: int = Field(default=10, ge=3, le=30)

    # ── MLB-Specific ──────────────────────────────────────────
    mlb_seasons_to_load: list[int] = Field(default_factory=lambda: list(range(2022, 2027)))

    # ── Monte Carlo ───────────────────────────────────────────
    mc_iterations: int = Field(default=10_000, ge=1_000, le=100_000)

    # ── Ensemble Weights (default equal, recalibrated by backtest) ──
    elo_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    efficiency_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    situational_weight: float = Field(default=0.15, ge=0.0, le=1.0)

    @field_validator("nfl_seasons_to_load", "mlb_seasons_to_load")
    @classmethod
    def validate_seasons(cls, v: list[int]) -> list[int]:
        for s in v:
            if not (1999 <= s <= 2030):
                raise ValueError(f"Season {s} out of valid range 1999-2030")
        return sorted(v)


settings = Settings()
