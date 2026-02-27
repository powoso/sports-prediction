"""Tests for NBA ratings engine and fatigue engine."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from core.enums import Sport
from core.models import Game
from features.nba.ratings import NBARatingsEngine
from features.nba.fatigue import NBAFatigueEngine


def _nba_game(home, away, days_ago=0, home_score=None, away_score=None):
    return Game(
        game_id=f"{home}-{away}",
        sport=Sport.NBA, season="2024-25", week=None,
        game_date=datetime(2024, 12, 1, tzinfo=timezone.utc) - timedelta(days=days_ago),
        home_team=home, away_team=away,
        home_score=home_score, away_score=away_score,
        is_completed=home_score is not None,
    )


class TestNBARatingsEngine:
    def test_default_features(self):
        engine = NBARatingsEngine()
        f = engine.compute_features("BOS", None)
        assert f["off_rating"] == 112.0
        assert f["net_rating"] == 0.0

    def test_from_dataframe(self):
        df = pd.DataFrame([{
            "TEAM_ABBREVIATION": "BOS",
            "OFF_RATING": 120.0,
            "DEF_RATING": 108.0,
            "NET_RATING": 12.0,
            "PACE": 98.5,
            "EFG_PCT": 0.55,
            "TM_TOV_PCT": 12.0,
            "OREB_PCT": 28.0,
            "FTA_RATE": 0.28,
            "OPP_EFG_PCT": 0.48,
            "OPP_TOV_PCT": 15.0,
            "OPP_OREB_PCT": 22.0,
            "OPP_FTA_RATE": 0.22,
            "W": 30, "L": 10, "W_PCT": 0.75, "GP": 40,
        }])
        engine = NBARatingsEngine(advanced_stats=df)
        f = engine.compute_features("BOS", None)
        assert f["off_rating"] == 120.0
        assert f["net_rating"] == 12.0
        assert f["efg_pct"] == 0.55

    def test_missing_team_default(self):
        df = pd.DataFrame([{"TEAM_ABBREVIATION": "BOS", "OFF_RATING": 120.0}])
        engine = NBARatingsEngine(advanced_stats=df)
        f = engine.compute_features("LAL", None)
        assert f["off_rating"] == 112.0

    def test_matchup_features(self):
        df = pd.DataFrame([
            {"TEAM_ABBREVIATION": "BOS", "OFF_RATING": 120.0, "DEF_RATING": 108.0, "NET_RATING": 12.0,
             "PACE": 98.0, "EFG_PCT": 0.55, "TM_TOV_PCT": 12.0, "OREB_PCT": 28.0, "FTA_RATE": 0.28,
             "OPP_EFG_PCT": 0.48, "OPP_TOV_PCT": 15.0, "OPP_OREB_PCT": 22.0, "OPP_FTA_RATE": 0.22,
             "W": 30, "L": 10, "W_PCT": 0.75, "GP": 40},
            {"TEAM_ABBREVIATION": "LAL", "OFF_RATING": 112.0, "DEF_RATING": 112.0, "NET_RATING": 0.0,
             "PACE": 100.0, "EFG_PCT": 0.50, "TM_TOV_PCT": 14.0, "OREB_PCT": 25.0, "FTA_RATE": 0.25,
             "OPP_EFG_PCT": 0.50, "OPP_TOV_PCT": 14.0, "OPP_OREB_PCT": 25.0, "OPP_FTA_RATE": 0.25,
             "W": 20, "L": 20, "W_PCT": 0.50, "GP": 40},
        ])
        engine = NBARatingsEngine(advanced_stats=df)
        mf = engine.compute_matchup_features("BOS", "LAL", None)
        assert mf["net_rating_diff"] == pytest.approx(12.0)
        assert mf["home_off_rating"] == 120.0
        assert mf["away_off_rating"] == 112.0

    def test_adjusted_ratings(self):
        engine = NBARatingsEngine()
        engine.set_game_ratings({
            "BOS": [
                {"game_id": "g1", "opponent": "LAL", "off_rating": 120.0, "def_rating": 105.0},
                {"game_id": "g2", "opponent": "NYK", "off_rating": 115.0, "def_rating": 110.0},
            ],
            "LAL": [
                {"game_id": "g1", "opponent": "BOS", "off_rating": 108.0, "def_rating": 115.0},
            ],
            "NYK": [
                {"game_id": "g2", "opponent": "BOS", "off_rating": 110.0, "def_rating": 112.0},
            ],
        })
        adj = engine.compute_adjusted_ratings(iterations=3)
        assert "BOS" in adj
        assert adj["BOS"]["adj_net_rating"] > adj["LAL"]["adj_net_rating"]

    def test_empty_game_ratings_fallback(self):
        engine = NBARatingsEngine()
        adj = engine.compute_adjusted_ratings()
        assert adj == {}


class TestNBAFatigueEngine:
    def test_no_recent_games(self):
        engine = NBAFatigueEngine()
        game = _nba_game("BOS", "LAL")
        f = engine.compute_features(game, [], [])
        assert f["home_rest_days"] == 3.0
        assert f["home_is_b2b"] == 0.0

    def test_back_to_back(self):
        engine = NBAFatigueEngine()
        game = _nba_game("BOS", "LAL", days_ago=0)
        recent_home = [_nba_game("BOS", "NYK", days_ago=1, home_score=110, away_score=105)]
        f = engine.compute_features(game, recent_home, [])
        assert f["home_is_b2b"] == 1.0
        assert f["home_rest_days"] <= 1

    def test_well_rested(self):
        engine = NBAFatigueEngine()
        game = _nba_game("BOS", "LAL", days_ago=0)
        recent_home = [_nba_game("BOS", "NYK", days_ago=5, home_score=110, away_score=105)]
        f = engine.compute_features(game, recent_home, [])
        assert f["home_is_b2b"] == 0.0
        assert f["home_rest_days"] == 5

    def test_rest_advantage(self):
        engine = NBAFatigueEngine()
        game = _nba_game("BOS", "LAL", days_ago=0)
        recent_home = [_nba_game("BOS", "NYK", days_ago=3, home_score=110, away_score=105)]
        recent_away = [_nba_game("LAL", "GSW", days_ago=1, home_score=100, away_score=98)]
        f = engine.compute_features(game, recent_home, recent_away)
        assert f["rest_advantage"] > 0  # Home has more rest

    def test_games_in_window(self):
        engine = NBAFatigueEngine()
        game = _nba_game("BOS", "LAL", days_ago=0)
        recent = [
            _nba_game("BOS", "NYK", days_ago=1, home_score=110, away_score=105),
            _nba_game("BOS", "MIA", days_ago=3, home_score=108, away_score=102),
            _nba_game("BOS", "PHI", days_ago=5, home_score=115, away_score=110),
        ]
        f = engine.compute_features(game, recent, [])
        assert f["home_games_last_7_days"] == 3
