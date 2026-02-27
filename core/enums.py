"""Enumerations for the sports prediction system."""

from __future__ import annotations

from enum import Enum


class Sport(str, Enum):
    NFL = "nfl"
    NBA = "nba"
    MLB = "mlb"


class Conference(str, Enum):
    # NFL
    AFC = "AFC"
    NFC = "NFC"
    # NBA
    EASTERN = "Eastern"
    WESTERN = "Western"
    # MLB
    AL = "AL"
    NL = "NL"


class MarketType(str, Enum):
    MONEYLINE = "moneyline"
    SPREAD = "spread"
    TOTAL = "total"
    PLAYER_PROP = "player_prop"
    SEASON_WIN_TOTAL = "season_win_total"
    DIVISION_WINNER = "division_winner"
    CONFERENCE_WINNER = "conference_winner"
    CHAMPION = "champion"


class EdgeType(str, Enum):
    GAME = "game"
    TOTAL = "total"
    PROP = "prop"
    SEASON = "season"


class Platform(str, Enum):
    KALSHI = "kalshi"
    POLYMARKET = "polymarket"


class VenueType(str, Enum):
    DOME = "dome"
    RETRACTABLE = "retractable"
    OUTDOOR = "outdoor"
    INDOOR = "indoor"  # NBA/MLB indoor arenas
