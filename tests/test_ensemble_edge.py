"""Tests for ensemble predictor and edge scanner."""

from datetime import datetime, timezone

import pytest

from core.enums import EdgeType, MarketType, Platform, Sport
from core.models import Edge, Game, MarketPrice, Prediction, VegasLine
from edge.scanner import EdgeScanner
from models.elo import EloModel
from models.ensemble import EnsemblePredictor


def _game(home="KC", away="BUF", home_score=27, away_score=17, completed=True):
    return Game(
        game_id="test", sport=Sport.NFL, season=2024, week=1,
        game_date=datetime(2024, 9, 8, tzinfo=timezone.utc),
        home_team=home, away_team=away,
        home_score=home_score, away_score=away_score,
        is_completed=completed,
    )


class TestEnsemblePredictor:
    def test_single_model(self):
        elo = EloModel(sport="nfl")
        ensemble = EnsemblePredictor(models=[elo], sport="nfl")
        game = _game(completed=False, home_score=None, away_score=None)
        pred = ensemble.predict(game)
        assert 0.0 < pred.home_win_prob < 1.0
        assert pred.model_name == "ensemble"

    def test_empty_models_returns_coinflip(self):
        ensemble = EnsemblePredictor(models=[], sport="nfl")
        game = _game(completed=False, home_score=None, away_score=None)
        pred = ensemble.predict(game)
        assert pred.home_win_prob == 0.5

    def test_custom_weights(self):
        elo = EloModel(sport="nfl")
        ensemble = EnsemblePredictor(models=[elo], sport="nfl", weights={"elo": 1.0})
        game = _game(completed=False, home_score=None, away_score=None)
        pred = ensemble.predict(game)
        assert pred.home_win_prob > 0.5  # HFA

    def test_backfill(self):
        elo = EloModel(sport="nfl")
        ensemble = EnsemblePredictor(models=[elo], sport="nfl")
        games = [_game("KC", "BUF", 27, 17, True), _game("BUF", "KC", 31, 24, True)]
        result = ensemble.backfill(games)
        assert "elo" in result

    def test_update_weights_from_rmse(self):
        elo = EloModel(sport="nfl")
        ensemble = EnsemblePredictor(models=[elo], sport="nfl")
        ensemble.update_weights_from_rmse({"elo": 0.2, "efficiency": 0.3})
        assert ensemble._weights["elo"] > ensemble._weights["efficiency"]

    def test_clipping(self):
        elo = EloModel(sport="nfl")
        ensemble = EnsemblePredictor(models=[elo], sport="nfl")
        game = _game(completed=False, home_score=None, away_score=None)
        pred = ensemble.predict(game)
        assert 0.02 <= pred.home_win_prob <= 0.98


class TestEdgeScanner:
    def test_detects_edge(self):
        scanner = EdgeScanner()
        pred = Prediction(
            game_id="g1", sport=Sport.NFL, model_name="elo",
            home_win_prob=0.70, away_win_prob=0.30,
        )
        market = MarketPrice(
            game_id="g1", platform=Platform.KALSHI,
            market_id="m1", market_type=MarketType.MONEYLINE,
            contract_title="KC wins", yes_price=0.55,
        )
        edges = scanner.scan(predictions=[pred], market_prices=[market])
        assert len(edges) >= 1
        assert edges[0].edge == pytest.approx(0.15, abs=0.01)

    def test_no_edge_when_close(self):
        scanner = EdgeScanner()
        pred = Prediction(
            game_id="g1", sport=Sport.NFL, model_name="elo",
            home_win_prob=0.56, away_win_prob=0.44,
        )
        market = MarketPrice(
            game_id="g1", platform=Platform.KALSHI,
            market_id="m1", market_type=MarketType.MONEYLINE,
            contract_title="KC wins", yes_price=0.54,
        )
        edges = scanner.scan(predictions=[pred], market_prices=[market])
        assert len(edges) == 0

    def test_sorts_by_abs_edge(self):
        scanner = EdgeScanner()
        preds = [
            Prediction(game_id="g1", sport=Sport.NFL, model_name="elo", home_win_prob=0.70, away_win_prob=0.30),
            Prediction(game_id="g2", sport=Sport.NFL, model_name="elo", home_win_prob=0.80, away_win_prob=0.20),
        ]
        markets = [
            MarketPrice(game_id="g1", platform=Platform.KALSHI, market_id="m1", market_type=MarketType.MONEYLINE, contract_title="KC", yes_price=0.55),
            MarketPrice(game_id="g2", platform=Platform.KALSHI, market_id="m2", market_type=MarketType.MONEYLINE, contract_title="BUF", yes_price=0.50),
        ]
        edges = scanner.scan(predictions=preds, market_prices=markets)
        if len(edges) >= 2:
            assert abs(edges[0].edge) >= abs(edges[1].edge)

    def test_scan_totals(self):
        scanner = EdgeScanner()
        edge = scanner.scan_totals("g1", predicted_total=52.0, market_total_line=44.5, sport="nfl")
        assert edge is not None
        assert edge.edge > 0

    def test_no_total_edge_when_close(self):
        scanner = EdgeScanner()
        edge = scanner.scan_totals("g1", predicted_total=45.0, market_total_line=44.5, sport="nfl")
        assert edge is None


class TestVegasLine:
    def test_implied_prob_favorite(self):
        vl = VegasLine(game_id="g1", source="test", home_ml=-150, away_ml=130)
        prob = vl.implied_home_prob
        assert prob is not None
        assert prob > 0.5

    def test_implied_prob_underdog(self):
        vl = VegasLine(game_id="g1", source="test", home_ml=200, away_ml=-250)
        prob = vl.implied_home_prob
        assert prob is not None
        assert prob < 0.5

    def test_implied_prob_none_when_missing(self):
        vl = VegasLine(game_id="g1", source="test")
        assert vl.implied_home_prob is None
