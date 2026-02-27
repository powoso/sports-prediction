"""Tests for the multi-sport Elo rating system."""

from datetime import datetime, timezone

import pytest

from core.enums import Sport, VenueType
from core.models import Game
from models.elo import (
    EloModel,
    expected_score,
    get_k_factor,
    mlb_k_factor,
    nba_k_factor,
    nfl_k_factor,
    regress_to_mean,
    update_ratings,
)


# ── Core Elo Math ────────────────────────────────────────────


class TestExpectedScore:
    def test_equal_ratings(self):
        assert expected_score(1500, 1500) == pytest.approx(0.5)

    def test_higher_rated_favored(self):
        assert expected_score(1600, 1400) > 0.5
        assert expected_score(1600, 1400) == pytest.approx(0.7597, abs=0.01)

    def test_lower_rated_underdog(self):
        assert expected_score(1400, 1600) < 0.5

    def test_symmetry(self):
        """P(A beats B) + P(B beats A) = 1."""
        pa = expected_score(1550, 1450)
        pb = expected_score(1450, 1550)
        assert pa + pb == pytest.approx(1.0)

    def test_extreme_difference(self):
        """Very large rating diff → probability close to 1."""
        assert expected_score(2000, 1000) > 0.99

    def test_output_range(self):
        """Expected score always in (0, 1)."""
        assert 0 < expected_score(1000, 2000) < 1
        assert 0 < expected_score(2000, 1000) < 1


class TestUpdateRatings:
    def test_winner_gains(self):
        new_a, new_b = update_ratings(1500, 1500, 1.0, 32)
        assert new_a > 1500
        assert new_b < 1500

    def test_loser_drops(self):
        new_a, new_b = update_ratings(1500, 1500, 0.0, 32)
        assert new_a < 1500
        assert new_b > 1500

    def test_draw_no_change_when_equal(self):
        new_a, new_b = update_ratings(1500, 1500, 0.5, 32)
        assert new_a == pytest.approx(1500, abs=0.01)
        assert new_b == pytest.approx(1500, abs=0.01)

    def test_conservation(self):
        """Total Elo is conserved in a zero-sum update."""
        new_a, new_b = update_ratings(1550, 1450, 1.0, 32)
        assert new_a + new_b == pytest.approx(1550 + 1450, abs=0.01)

    def test_upset_larger_change(self):
        """Beating a much higher-rated opponent → larger rating change."""
        # Underdog wins
        a1, _ = update_ratings(1400, 1600, 1.0, 32)
        # Favorite wins
        a2, _ = update_ratings(1600, 1400, 1.0, 32)
        assert (a1 - 1400) > (a2 - 1600)  # Underdog's gain > Favorite's gain


# ── Sport-Specific K-Factors ────────────────────────────────


class TestKFactors:
    def test_nfl_blowout_higher_k(self):
        """NFL blowout → higher K than close game."""
        k_close = nfl_k_factor(17, 14)
        k_blowout = nfl_k_factor(42, 10)
        assert k_blowout > k_close

    def test_nfl_playoff_boost(self):
        k_reg = nfl_k_factor(28, 21, is_playoff=False)
        k_play = nfl_k_factor(28, 21, is_playoff=True)
        assert k_play > k_reg

    def test_nfl_k_capped(self):
        """K-factor shouldn't go to infinity even with 50-pt margin."""
        k = nfl_k_factor(56, 0)
        assert k < 200

    def test_nba_lower_base_k(self):
        """NBA base K (20) < NFL base K (32)."""
        k_nba = nba_k_factor(110, 105)
        k_nfl = nfl_k_factor(28, 24)
        # NBA base is lower overall
        assert nba_k_factor(0, 0) < nfl_k_factor(0, 0)  # Even at 0 margin

    def test_mlb_lowest_k(self):
        """MLB K should be very low for normal games."""
        k = mlb_k_factor(5, 3)
        assert k < 10

    def test_mlb_blowout_boost(self):
        k_normal = mlb_k_factor(5, 3)
        k_blow = mlb_k_factor(15, 2)
        assert k_blow > k_normal

    def test_get_k_factor_dispatch(self):
        assert get_k_factor("nfl", 28, 21) == nfl_k_factor(28, 21)
        assert get_k_factor("nba", 110, 105) == nba_k_factor(110, 105)
        assert get_k_factor("mlb", 5, 3) == mlb_k_factor(5, 3)


# ── Season Regression ────────────────────────────────────────


class TestRegression:
    def test_high_rating_regresses_down(self):
        assert regress_to_mean(1700, "nfl") < 1700

    def test_low_rating_regresses_up(self):
        assert regress_to_mean(1300, "nfl") > 1300

    def test_mean_stays_near_mean(self):
        assert regress_to_mean(1505, "nfl") == pytest.approx(1505, abs=1)

    def test_nfl_regression_amount(self):
        """NFL regresses 25% toward 1505."""
        result = regress_to_mean(1600, "nfl")
        expected = 1600 * 0.75 + 1505 * 0.25
        assert result == pytest.approx(expected)

    def test_nba_less_regression(self):
        """NBA regresses 20% (less than NFL's 25%)."""
        nfl_regressed = regress_to_mean(1600, "nfl")
        nba_regressed = regress_to_mean(1600, "nba")
        # NBA regresses less, so should be higher (closer to original 1600)
        assert nba_regressed > nfl_regressed


# ── EloModel Integration ────────────────────────────────────


def _make_game(
    home: str, away: str, home_score: int, away_score: int,
    game_id: str = "test", season: int = 2024, is_completed: bool = True,
) -> Game:
    return Game(
        game_id=game_id, sport=Sport.NFL, season=season, week=1,
        game_date=datetime(2024, 9, 8, tzinfo=timezone.utc),
        home_team=home, away_team=away,
        home_score=home_score, away_score=away_score,
        is_completed=is_completed,
    )


class TestEloModel:
    def test_predict_equal_teams_home_favored(self):
        """With equal Elo, home team should be slightly favored due to HFA."""
        model = EloModel(sport="nfl")
        game = _make_game("KC", "BUF", None, None, is_completed=False)
        pred = model.predict(game)
        assert pred.home_win_prob > 0.5
        assert pred.away_win_prob < 0.5
        assert pred.home_win_prob + pred.away_win_prob == pytest.approx(1.0)

    def test_update_changes_ratings(self):
        model = EloModel(sport="nfl")
        game = _make_game("KC", "BUF", 27, 17)
        model.update(game)
        assert model.get_rating("KC") > 1500
        assert model.get_rating("BUF") < 1500

    def test_update_records_history(self):
        model = EloModel(sport="nfl")
        game = _make_game("KC", "BUF", 27, 17)
        model.update(game)
        assert len(model.history) == 2  # One entry per team

    def test_backfill_processes_games(self):
        model = EloModel(sport="nfl")
        games = [
            _make_game("KC", "BUF", 27, 17, "g1"),
            _make_game("BUF", "KC", 31, 24, "g2"),
        ]
        result = model.backfill(games)
        assert result["games_processed"] == 2
        assert result["teams_rated"] == 2

    def test_backfill_skips_incomplete(self):
        model = EloModel(sport="nfl")
        games = [
            _make_game("KC", "BUF", 27, 17, "g1"),
            _make_game("KC", "BUF", None, None, "g2", is_completed=False),
        ]
        result = model.backfill(games)
        assert result["games_processed"] == 1
        assert result["games_skipped"] == 1

    def test_new_season_regresses(self):
        model = EloModel(sport="nfl")
        game = _make_game("KC", "BUF", 35, 10, "g1")
        model.update(game)
        kc_before = model.get_rating("KC")
        model.new_season()
        kc_after = model.get_rating("KC")
        # Should regress toward mean
        assert abs(kc_after - 1505) < abs(kc_before - 1505)

    def test_leaderboard(self):
        model = EloModel(sport="nfl")
        games = [
            _make_game("KC", "BUF", 27, 17, "g1"),
            _make_game("KC", "NYJ", 31, 10, "g2"),
            _make_game("BUF", "NYJ", 24, 21, "g3"),
        ]
        model.backfill(games)
        board = model.leaderboard(min_games=1)
        assert board[0]["team"] == "KC"  # KC won both games
        assert len(board) == 3

    def test_predict_returns_prediction_object(self):
        model = EloModel(sport="nfl")
        game = _make_game("KC", "BUF", None, None, is_completed=False)
        pred = model.predict(game)
        assert pred.sport == Sport.NFL
        assert pred.model_name == "elo"
        assert 0.0 < pred.home_win_prob < 1.0
        assert pred.features["home_elo"] == 1500.0

    def test_nba_model(self):
        model = EloModel(sport="nba")
        game = Game(
            game_id="nba1", sport=Sport.NBA, season="2024-25", week=None,
            game_date=datetime(2024, 11, 1, tzinfo=timezone.utc),
            home_team="BOS", away_team="LAL",
            home_score=None, away_score=None,
        )
        pred = model.predict(game)
        # NBA HFA is 70 > NFL's 48, so larger home advantage
        assert pred.home_win_prob > 0.5
