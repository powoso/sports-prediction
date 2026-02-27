"""Tests for ensemble prediction and edge detection."""

from datetime import datetime, timezone

import pytest

from core.enums import EdgeType, MarketType, Platform, Sport
from core.models import Edge, Game, MarketPrice, Prediction, VegasLine
from edge.scanner import EdgeScanner
from models.calibration import PlattCalibrator, brier_score
from models.efficiency import EfficiencyModel
from models.elo import EloModel
from models.ensemble import EnsemblePredictor


def _make_game(
    home: str = "KC", away: str = "BUF",
    home_score: int | None = None, away_score: int | None = None,
    game_id: str = "test",
) -> Game:
    return Game(
        game_id=game_id, sport=Sport.NFL, season=2024, week=1,
        game_date=datetime(2024, 9, 8, tzinfo=timezone.utc),
        home_team=home, away_team=away,
        home_score=home_score, away_score=away_score,
        is_completed=home_score is not None,
    )


# ── Ensemble Tests ────────────────────────────────────────────


class TestEnsemblePredictor:
    def test_ensemble_combines_models(self):
        elo = EloModel(sport="nfl")
        eff = EfficiencyModel(sport="nfl")
        eff.set_team_features({
            "KC": {"off_epa_per_play": 0.15, "def_epa_per_play": -0.05, "net_epa_per_play": 0.20},
            "BUF": {"off_epa_per_play": 0.05, "def_epa_per_play": 0.02, "net_epa_per_play": 0.03},
        })

        ensemble = EnsemblePredictor(models=[elo, eff], sport="nfl")
        game = _make_game()
        pred = ensemble.predict(game)

        assert pred.model_name == "ensemble"
        assert 0.02 <= pred.home_win_prob <= 0.98
        assert pred.home_win_prob + pred.away_win_prob == pytest.approx(1.0, abs=0.01)

    def test_ensemble_stores_sub_model_probs(self):
        elo = EloModel(sport="nfl")
        eff = EfficiencyModel(sport="nfl")
        ensemble = EnsemblePredictor(models=[elo, eff], sport="nfl")
        game = _make_game()
        pred = ensemble.predict(game)

        assert "elo_prob" in pred.features
        assert "efficiency_prob" in pred.features

    def test_ensemble_fallback_when_no_models(self):
        ensemble = EnsemblePredictor(models=[], sport="nfl")
        game = _make_game()
        pred = ensemble.predict(game)
        assert pred.home_win_prob == 0.5

    def test_custom_weights(self):
        elo = EloModel(sport="nfl")
        eff = EfficiencyModel(sport="nfl")

        # All weight on Elo
        ensemble = EnsemblePredictor(
            models=[elo, eff], sport="nfl",
            weights={"elo": 1.0, "efficiency": 0.0},
        )
        game = _make_game()
        pred_elo_only = ensemble.predict(game)
        elo_pred = elo.predict(game)

        # Should be very close to Elo prediction (calibration may shift slightly)
        assert abs(pred_elo_only.home_win_prob - elo_pred.home_win_prob) < 0.05

    def test_update_weights_from_rmse(self):
        elo = EloModel(sport="nfl")
        eff = EfficiencyModel(sport="nfl")
        ensemble = EnsemblePredictor(models=[elo, eff], sport="nfl")

        # Efficiency has lower RMSE → should get higher weight
        ensemble.update_weights_from_rmse({"elo": 0.30, "efficiency": 0.20})
        assert ensemble._weights["efficiency"] > ensemble._weights["elo"]


# ── Edge Scanner Tests ────────────────────────────────────────


class TestEdgeScanner:
    def test_detect_edge(self):
        scanner = EdgeScanner()
        prediction = Prediction(
            game_id="g1", sport=Sport.NFL, model_name="ensemble",
            home_win_prob=0.65, away_win_prob=0.35, confidence=0.8,
        )
        market = MarketPrice(
            game_id="g1", platform=Platform.KALSHI, market_id="NFL-KC-W",
            market_type=MarketType.MONEYLINE, contract_title="KC wins",
            yes_price=0.55,
        )

        edges = scanner.scan(predictions=[prediction], market_prices=[market])
        assert len(edges) == 1
        assert edges[0].edge == pytest.approx(0.10, abs=0.01)
        assert edges[0].model_prob == 0.65
        assert edges[0].market_prob == 0.55

    def test_no_edge_when_close(self):
        scanner = EdgeScanner()
        prediction = Prediction(
            game_id="g1", sport=Sport.NFL, model_name="ensemble",
            home_win_prob=0.57, away_win_prob=0.43, confidence=0.8,
        )
        market = MarketPrice(
            game_id="g1", platform=Platform.KALSHI, market_id="NFL-KC-W",
            market_type=MarketType.MONEYLINE, contract_title="KC wins",
            yes_price=0.55,
        )

        edges = scanner.scan(predictions=[prediction], market_prices=[market])
        assert len(edges) == 0  # 0.02 edge < 0.05 threshold

    def test_negative_edge(self):
        """Model thinks market is overpriced → sell/bet NO signal."""
        scanner = EdgeScanner()
        prediction = Prediction(
            game_id="g1", sport=Sport.NFL, model_name="ensemble",
            home_win_prob=0.40, away_win_prob=0.60, confidence=0.8,
        )
        market = MarketPrice(
            game_id="g1", platform=Platform.POLYMARKET, market_id="poly-1",
            market_type=MarketType.MONEYLINE, contract_title="KC wins",
            yes_price=0.55,
        )

        edges = scanner.scan(predictions=[prediction], market_prices=[market])
        assert len(edges) == 1
        assert edges[0].edge < 0  # Negative edge

    def test_edges_sorted_by_abs_edge(self):
        scanner = EdgeScanner()
        predictions = [
            Prediction(game_id="g1", sport=Sport.NFL, model_name="e", home_win_prob=0.70, away_win_prob=0.30, confidence=0.8),
            Prediction(game_id="g2", sport=Sport.NFL, model_name="e", home_win_prob=0.90, away_win_prob=0.10, confidence=0.8),
        ]
        markets = [
            MarketPrice(game_id="g1", platform=Platform.KALSHI, market_id="m1", market_type=MarketType.MONEYLINE, contract_title="t1", yes_price=0.55),
            MarketPrice(game_id="g2", platform=Platform.KALSHI, market_id="m2", market_type=MarketType.MONEYLINE, contract_title="t2", yes_price=0.55),
        ]

        edges = scanner.scan(predictions=predictions, market_prices=markets)
        assert len(edges) == 2
        assert edges[0].abs_edge >= edges[1].abs_edge


# ── VegasLine Tests ──────────────────────────────────────────


class TestVegasLine:
    def test_implied_prob_favorite(self):
        line = VegasLine(game_id="g1", source="test", home_ml=-200, away_ml=170)
        prob = line.implied_home_prob
        assert prob is not None
        assert prob > 0.5  # Favorite

    def test_implied_prob_underdog(self):
        line = VegasLine(game_id="g1", source="test", home_ml=150, away_ml=-180)
        prob = line.implied_home_prob
        assert prob is not None
        assert prob < 0.5  # Underdog

    def test_implied_prob_no_odds(self):
        line = VegasLine(game_id="g1", source="test")
        assert line.implied_home_prob is None

    def test_implied_prob_even(self):
        line = VegasLine(game_id="g1", source="test", home_ml=-110, away_ml=-110)
        prob = line.implied_home_prob
        assert prob is not None
        assert prob == pytest.approx(0.5, abs=0.01)
