"""Tests for NFL EPA-based efficiency features."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from core.enums import Sport
from core.models import Game
from features.nfl.efficiency import NFLEfficiencyEngine
from models.efficiency import EfficiencyModel


# ── Test Data Fixtures ────────────────────────────────────────


def _make_pbp(n_plays: int = 200, teams: list[str] | None = None) -> pd.DataFrame:
    """Create synthetic play-by-play data for testing."""
    rng = np.random.default_rng(42)
    if teams is None:
        teams = ["KC", "BUF"]

    rows = []
    for i in range(n_plays):
        off = teams[i % len(teams)]
        def_ = teams[(i + 1) % len(teams)]
        play_type = rng.choice(["pass", "run"], p=[0.6, 0.4])
        epa = rng.normal(0.0 if off == teams[0] else -0.05, 0.8)

        rows.append({
            "season": 2024,
            "season_type": "REG",
            "week": (i // 20) + 1,
            "posteam": off,
            "defteam": def_,
            "play_type": play_type,
            "epa": epa,
            "yards_gained": max(0, int(rng.normal(5, 8))),
            "yardline_100": rng.integers(1, 100),
            "touchdown": 1 if rng.random() < 0.05 else 0,
            "interception": 1 if rng.random() < 0.02 else 0,
            "fumble_lost": 1 if rng.random() < 0.01 else 0,
        })

    return pd.DataFrame(rows)


def _make_multi_team_pbp(n_teams: int = 6, plays_per_matchup: int = 50) -> pd.DataFrame:
    """Create PBP with multiple teams for opponent adjustment testing."""
    rng = np.random.default_rng(123)
    teams = [f"T{i}" for i in range(n_teams)]

    # Assign "true quality" so we can verify adjusted efficiency recovers it
    true_quality = {t: rng.normal(0.0, 0.1) for t in teams}

    rows = []
    play_id = 0
    for i, off in enumerate(teams):
        for j, def_ in enumerate(teams):
            if i == j:
                continue
            for _ in range(plays_per_matchup):
                epa = true_quality[off] - true_quality[def_] + rng.normal(0, 0.5)
                rows.append({
                    "season": 2024,
                    "season_type": "REG",
                    "week": 1 + (play_id // 100),
                    "posteam": off,
                    "defteam": def_,
                    "play_type": rng.choice(["pass", "run"]),
                    "epa": epa,
                    "yards_gained": max(0, int(rng.normal(5, 8))),
                    "yardline_100": rng.integers(1, 100),
                    "touchdown": 0,
                    "interception": 0,
                    "fumble_lost": 0,
                })
                play_id += 1

    return pd.DataFrame(rows)


# ── NFLEfficiencyEngine Tests ────────────────────────────────


class TestNFLEfficiencyEngine:
    def test_compute_features_returns_expected_keys(self):
        pbp = _make_pbp()
        engine = NFLEfficiencyEngine(pbp)
        features = engine.compute_features("KC", 2024)
        expected_keys = [
            "off_epa_per_play", "def_epa_per_play", "net_epa_per_play",
            "pass_epa", "rush_epa", "success_rate", "def_success_rate",
            "explosive_play_rate", "turnover_rate", "red_zone_td_rate",
            "off_plays", "def_plays", "pass_rate",
        ]
        for key in expected_keys:
            assert key in features, f"Missing feature: {key}"

    def test_epa_values_reasonable(self):
        pbp = _make_pbp()
        engine = NFLEfficiencyEngine(pbp)
        features = engine.compute_features("KC", 2024)
        # EPA per play is typically between -0.3 and +0.3 for a team
        assert -1.0 < features["off_epa_per_play"] < 1.0
        assert -1.0 < features["def_epa_per_play"] < 1.0

    def test_success_rate_in_range(self):
        pbp = _make_pbp()
        engine = NFLEfficiencyEngine(pbp)
        features = engine.compute_features("KC", 2024)
        assert 0.0 <= features["success_rate"] <= 1.0
        assert 0.0 <= features["def_success_rate"] <= 1.0

    def test_pass_rate_in_range(self):
        pbp = _make_pbp()
        engine = NFLEfficiencyEngine(pbp)
        features = engine.compute_features("KC", 2024)
        assert 0.0 <= features["pass_rate"] <= 1.0

    def test_through_week_filter(self):
        pbp = _make_pbp(400)
        engine = NFLEfficiencyEngine(pbp)
        f_all = engine.compute_features("KC", 2024)
        f_early = engine.compute_features("KC", 2024, through_week=3)
        # Fewer plays when filtered to early weeks
        assert f_early["off_plays"] <= f_all["off_plays"]

    def test_caching(self):
        pbp = _make_pbp()
        engine = NFLEfficiencyEngine(pbp)
        f1 = engine.compute_features("KC", 2024, through_week=5)
        f2 = engine.compute_features("KC", 2024, through_week=5)
        assert f1 is f2  # Same cached object

    def test_compute_all_teams(self):
        pbp = _make_pbp()
        engine = NFLEfficiencyEngine(pbp)
        all_teams = engine.compute_all_teams(2024)
        assert "KC" in all_teams
        assert "BUF" in all_teams
        assert "off_epa_per_play" in all_teams["KC"]

    def test_compute_matchup_features(self):
        pbp = _make_pbp()
        engine = NFLEfficiencyEngine(pbp)
        matchup = engine.compute_matchup_features("KC", "BUF", 2024)
        assert "home_off_epa_per_play" in matchup
        assert "away_off_epa_per_play" in matchup
        assert "epa_diff" in matchup

    def test_no_data_raises(self):
        engine = NFLEfficiencyEngine()
        with pytest.raises(ValueError, match="Play-by-play data not loaded"):
            engine.compute_features("KC", 2024)


class TestOpponentAdjustment:
    def test_adjusted_returns_all_teams(self):
        pbp = _make_multi_team_pbp()
        engine = NFLEfficiencyEngine(pbp)
        adjusted = engine.compute_adjusted_efficiency(2024)
        assert len(adjusted) == 6  # All 6 teams

    def test_adjusted_has_expected_keys(self):
        pbp = _make_multi_team_pbp()
        engine = NFLEfficiencyEngine(pbp)
        adjusted = engine.compute_adjusted_efficiency(2024)
        for team_f in adjusted.values():
            assert "adj_off_epa" in team_f
            assert "adj_def_epa" in team_f
            assert "adj_net_epa" in team_f

    def test_adjusted_net_is_diff(self):
        """adj_net = adj_off - adj_def."""
        pbp = _make_multi_team_pbp()
        engine = NFLEfficiencyEngine(pbp)
        adjusted = engine.compute_adjusted_efficiency(2024)
        for team_f in adjusted.values():
            assert team_f["adj_net_epa"] == pytest.approx(
                team_f["adj_off_epa"] - team_f["adj_def_epa"], abs=0.001
            )

    def test_adjusted_values_centered(self):
        """Average adjusted off/def EPA should be near zero (zero-sum)."""
        pbp = _make_multi_team_pbp()
        engine = NFLEfficiencyEngine(pbp)
        adjusted = engine.compute_adjusted_efficiency(2024)
        avg_off = np.mean([f["adj_off_epa"] for f in adjusted.values()])
        avg_def = np.mean([f["adj_def_epa"] for f in adjusted.values()])
        # Should be near zero due to ridge regression centering
        assert abs(avg_off) < 0.1
        assert abs(avg_def) < 0.1


# ── EfficiencyModel Tests ────────────────────────────────────


class TestEfficiencyModel:
    def test_predict_with_features(self):
        model = EfficiencyModel(sport="nfl")
        game = Game(
            game_id="test", sport=Sport.NFL, season=2024, week=1,
            game_date=datetime(2024, 9, 8, tzinfo=timezone.utc),
            home_team="KC", away_team="BUF",
        )
        features = {"epa_diff": 0.1, "rest_advantage": 0.0}
        pred = model.predict(game, features)
        # Positive EPA diff → home favored
        assert pred.home_win_prob > 0.5
        assert pred.model_name == "efficiency"

    def test_predict_negative_epa_diff(self):
        model = EfficiencyModel(sport="nfl")
        game = Game(
            game_id="test", sport=Sport.NFL, season=2024, week=1,
            game_date=datetime(2024, 9, 8, tzinfo=timezone.utc),
            home_team="KC", away_team="BUF",
        )
        features = {"epa_diff": -0.2, "rest_advantage": 0.0}
        pred = model.predict(game, features)
        # Despite HFA, very negative EPA diff should favor away team
        assert pred.home_win_prob < 0.5

    def test_predict_clipped(self):
        """Probabilities should be clipped to [0.02, 0.98]."""
        model = EfficiencyModel(sport="nfl")
        game = Game(
            game_id="test", sport=Sport.NFL, season=2024, week=1,
            game_date=datetime(2024, 9, 8, tzinfo=timezone.utc),
            home_team="KC", away_team="BUF",
        )
        features = {"epa_diff": 5.0}  # Extreme value
        pred = model.predict(game, features)
        assert pred.home_win_prob <= 0.98
        assert pred.home_win_prob >= 0.02

    def test_nba_model(self):
        model = EfficiencyModel(sport="nba")
        game = Game(
            game_id="test", sport=Sport.NBA, season="2024-25", week=None,
            game_date=datetime(2024, 11, 1, tzinfo=timezone.utc),
            home_team="BOS", away_team="LAL",
        )
        features = {"epa_diff": 5.0}  # Net rating diff of +5
        pred = model.predict(game, features)
        assert pred.home_win_prob > 0.5

    def test_team_features_lookup(self):
        model = EfficiencyModel(sport="nfl")
        model.set_team_features({
            "KC": {"off_epa_per_play": 0.15, "def_epa_per_play": -0.05, "net_epa_per_play": 0.20},
            "BUF": {"off_epa_per_play": 0.10, "def_epa_per_play": 0.00, "net_epa_per_play": 0.10},
        })
        game = Game(
            game_id="test", sport=Sport.NFL, season=2024, week=1,
            game_date=datetime(2024, 9, 8, tzinfo=timezone.utc),
            home_team="KC", away_team="BUF",
        )
        pred = model.predict(game)
        assert pred.home_win_prob > 0.5  # KC better efficiency + home
