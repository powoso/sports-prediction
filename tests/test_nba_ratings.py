"""Tests for NBA net rating features and fatigue calculations."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from core.enums import Sport, VenueType
from core.models import Game
from features.nba.ratings import NBARatingsEngine
from features.nba.fatigue import NBAFatigueEngine


# ── NBARatingsEngine Tests ────────────────────────────────────


def _make_advanced_stats_df(team: str = "BOS", **overrides) -> pd.DataFrame:
    """Create a mock advanced stats DataFrame matching nba_api format."""
    data = {
        "TEAM_ABBREVIATION": [team],
        "OFF_RATING": [115.0],
        "DEF_RATING": [108.0],
        "NET_RATING": [7.0],
        "PACE": [100.5],
        "EFG_PCT": [0.55],
        "TM_TOV_PCT": [13.5],
        "OREB_PCT": [26.0],
        "FTA_RATE": [0.28],
        "OPP_EFG_PCT": [0.50],
        "OPP_TOV_PCT": [14.5],
        "OPP_OREB_PCT": [24.0],
        "OPP_FTA_RATE": [0.24],
        "W": [25],
        "L": [10],
        "W_PCT": [0.714],
        "GP": [35],
    }
    data.update(overrides)
    return pd.DataFrame(data)


class TestNBARatingsEngine:
    def test_compute_features_from_stats_df(self):
        df = _make_advanced_stats_df()
        engine = NBARatingsEngine(advanced_stats=df)
        features = engine.compute_features("BOS", "2024-25")

        assert features["off_rating"] == pytest.approx(115.0)
        assert features["def_rating"] == pytest.approx(108.0)
        assert features["net_rating"] == pytest.approx(7.0)
        assert features["pace"] == pytest.approx(100.5)

    def test_four_factors_present(self):
        df = _make_advanced_stats_df()
        engine = NBARatingsEngine(advanced_stats=df)
        features = engine.compute_features("BOS", "2024-25")

        # Dean Oliver's Four Factors
        assert "efg_pct" in features
        assert "tov_pct" in features
        assert "orb_pct" in features
        assert "ft_rate" in features
        # Defensive Four Factors
        assert "opp_efg_pct" in features
        assert "opp_tov_pct" in features

    def test_efg_pct_from_data(self):
        df = _make_advanced_stats_df(EFG_PCT=[0.55])
        engine = NBARatingsEngine(advanced_stats=df)
        features = engine.compute_features("BOS", "2024-25")
        assert features["efg_pct"] == pytest.approx(0.55)

    def test_defaults_without_data(self):
        engine = NBARatingsEngine()
        features = engine.compute_features("BOS", "2024-25")
        assert features["off_rating"] == pytest.approx(112.0)
        assert features["net_rating"] == pytest.approx(0.0)
        assert features["pace"] == pytest.approx(100.0)

    def test_defaults_for_unknown_team(self):
        df = _make_advanced_stats_df("BOS")
        engine = NBARatingsEngine(advanced_stats=df)
        features = engine.compute_features("XXX", "2024-25")  # Unknown team
        assert features["off_rating"] == pytest.approx(112.0)

    def test_matchup_features(self):
        df = pd.concat([
            _make_advanced_stats_df("BOS", NET_RATING=[7.0]),
            _make_advanced_stats_df("LAL", NET_RATING=[-2.0]),
        ], ignore_index=True)
        engine = NBARatingsEngine(advanced_stats=df)
        matchup = engine.compute_matchup_features("BOS", "LAL", "2024-25")

        assert "home_net_rating" in matchup
        assert "away_net_rating" in matchup
        assert matchup["net_rating_diff"] == pytest.approx(9.0)  # 7 - (-2)
        assert "pace_avg" in matchup

    def test_record_features(self):
        df = _make_advanced_stats_df(W=[40], L=[15], W_PCT=[0.727])
        engine = NBARatingsEngine(advanced_stats=df)
        features = engine.compute_features("BOS", "2024-25")
        assert features["wins"] == 40.0
        assert features["losses"] == 15.0
        assert features["win_pct"] == pytest.approx(0.727)


# ── NBAFatigueEngine Tests ────────────────────────────────────


def _make_nba_game(
    home: str, away: str, game_date: datetime, game_id: str = "g1"
) -> Game:
    return Game(
        game_id=game_id, sport=Sport.NBA, season="2024-25", week=None,
        game_date=game_date, home_team=home, away_team=away,
        is_completed=True, home_score=110, away_score=105,
    )


class TestNBAFatigueEngine:
    def test_back_to_back_detected(self):
        engine = NBAFatigueEngine()
        today = datetime(2024, 11, 5, 19, 0, tzinfo=timezone.utc)
        game = _make_nba_game("BOS", "MIA", today, "today_game")

        home_recent = [
            _make_nba_game("BOS", "NYK", today - timedelta(days=1), "g_yesterday"),
        ]
        away_recent = [
            _make_nba_game("CHI", "MIA", today - timedelta(days=3), "g_3days"),
        ]

        features = engine.compute_features(game, home_recent, away_recent)
        assert features["home_is_b2b"] == 1.0
        assert features["away_is_b2b"] == 0.0
        assert features["b2b_mismatch"] == pytest.approx(-1.0)  # Away not B2B, home is

    def test_no_back_to_back(self):
        engine = NBAFatigueEngine()
        today = datetime(2024, 11, 5, 19, 0, tzinfo=timezone.utc)
        game = _make_nba_game("BOS", "MIA", today)

        home_recent = [
            _make_nba_game("BOS", "NYK", today - timedelta(days=3), "g_3days"),
        ]
        away_recent = [
            _make_nba_game("CHI", "MIA", today - timedelta(days=2), "g_2days"),
        ]

        features = engine.compute_features(game, home_recent, away_recent)
        assert features["home_is_b2b"] == 0.0
        assert features["away_is_b2b"] == 0.0

    def test_rest_days(self):
        engine = NBAFatigueEngine()
        today = datetime(2024, 11, 5, 19, 0, tzinfo=timezone.utc)
        game = _make_nba_game("BOS", "MIA", today)

        home_recent = [
            _make_nba_game("BOS", "NYK", today - timedelta(days=4), "g_4days"),
        ]
        away_recent = [
            _make_nba_game("MIA", "ORL", today - timedelta(days=1), "g_yesterday"),
        ]

        features = engine.compute_features(game, home_recent, away_recent)
        assert features["home_rest_days"] == pytest.approx(4.0, abs=0.5)
        assert features["away_rest_days"] == pytest.approx(1.0, abs=0.5)
        assert features["rest_advantage"] > 0  # Home has more rest

    def test_defaults_no_recent_games(self):
        engine = NBAFatigueEngine()
        today = datetime(2024, 11, 5, 19, 0, tzinfo=timezone.utc)
        game = _make_nba_game("BOS", "MIA", today)

        features = engine.compute_features(game, [], [])
        assert features["home_is_b2b"] == 0.0
        assert features["home_rest_days"] >= 2.0

    def test_3_in_4_detected(self):
        engine = NBAFatigueEngine()
        today = datetime(2024, 11, 5, 19, 0, tzinfo=timezone.utc)
        game = _make_nba_game("BOS", "MIA", today)

        home_recent = [
            _make_nba_game("BOS", "NYK", today - timedelta(days=1), "g1"),
            _make_nba_game("BOS", "PHI", today - timedelta(days=3), "g2"),
            _make_nba_game("BOS", "BKN", today - timedelta(days=4), "g3"),
        ]

        features = engine.compute_features(game, home_recent, [])
        assert features["home_is_3_in_4"] == 1.0

    def test_games_last_7_days(self):
        engine = NBAFatigueEngine()
        today = datetime(2024, 11, 10, 19, 0, tzinfo=timezone.utc)
        game = _make_nba_game("BOS", "MIA", today)

        home_recent = [
            _make_nba_game("BOS", "NYK", today - timedelta(days=1), "g1"),
            _make_nba_game("BOS", "PHI", today - timedelta(days=3), "g2"),
            _make_nba_game("BOS", "BKN", today - timedelta(days=5), "g3"),
            _make_nba_game("BOS", "TOR", today - timedelta(days=10), "g4"),  # Outside 7 days
        ]

        features = engine.compute_features(game, home_recent, [])
        assert features["home_games_last_7_days"] == 3.0
