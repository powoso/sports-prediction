"""Tests for probability calibration and Brier score."""

import random

import pytest

from models.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    brier_score,
    calibration_curve,
)


# ── Brier Score Tests ────────────────────────────────────────


class TestBrierScore:
    def test_perfect_predictions(self):
        """Perfect predictions → Brier score = 0."""
        preds = [1.0, 0.0, 1.0, 0.0]
        outcomes = [1.0, 0.0, 1.0, 0.0]
        assert brier_score(preds, outcomes) == pytest.approx(0.0)

    def test_worst_predictions(self):
        """Worst possible → Brier score = 1."""
        preds = [1.0, 0.0, 1.0, 0.0]
        outcomes = [0.0, 1.0, 0.0, 1.0]
        assert brier_score(preds, outcomes) == pytest.approx(1.0)

    def test_coin_flip(self):
        """Always predicting 50% → Brier = 0.25."""
        preds = [0.5] * 100
        outcomes = [1.0] * 50 + [0.0] * 50
        assert brier_score(preds, outcomes) == pytest.approx(0.25)

    def test_better_than_coin_flip(self):
        """Predictions correlated with outcomes → Brier < 0.25."""
        random.seed(42)
        preds = []
        outcomes = []
        for _ in range(500):
            true = random.choice([0.0, 1.0])
            # Model gives true class higher probability (strong signal)
            pred = 0.3 + 0.4 * true + random.gauss(0, 0.08)
            pred = max(0.01, min(0.99, pred))
            preds.append(pred)
            outcomes.append(true)
        assert brier_score(preds, outcomes) < 0.25

    def test_empty_returns_1(self):
        assert brier_score([], []) == 1.0


# ── Calibration Curve Tests ──────────────────────────────────


class TestCalibrationCurve:
    def test_returns_bins(self):
        random.seed(42)
        preds = [random.uniform(0, 1) for _ in range(200)]
        outcomes = [1.0 if p > 0.5 + random.gauss(0, 0.1) else 0.0 for p in preds]
        curve = calibration_curve(preds, outcomes, n_bins=10)
        assert len(curve) > 0
        assert all("bin_center" in b and "predicted_avg" in b and "actual_avg" in b for b in curve)

    def test_perfect_calibration(self):
        """Well-calibrated model → predicted_avg ≈ actual_avg in each bin."""
        random.seed(42)
        n = 10000
        preds = [random.uniform(0.1, 0.9) for _ in range(n)]
        outcomes = [1.0 if random.random() < p else 0.0 for p in preds]
        curve = calibration_curve(preds, outcomes, n_bins=5)

        for b in curve:
            # With 10K samples, each bin should be roughly calibrated
            assert abs(b["predicted_avg"] - b["actual_avg"]) < 0.05

    def test_bin_count_field(self):
        preds = [0.1] * 50 + [0.9] * 50
        outcomes = [0.0] * 50 + [1.0] * 50
        curve = calibration_curve(preds, outcomes, n_bins=10)
        total = sum(b["count"] for b in curve)
        assert total == 100


# ── Platt Calibrator Tests ───────────────────────────────────


class TestPlattCalibrator:
    def test_not_fitted_passthrough(self):
        cal = PlattCalibrator()
        assert cal.calibrate(0.7) == 0.7
        assert not cal.is_fitted

    def test_fit_and_calibrate(self):
        cal = PlattCalibrator()
        random.seed(42)
        n = 500
        preds = [random.uniform(0.1, 0.9) for _ in range(n)]
        outcomes = [1.0 if random.random() < p else 0.0 for p in preds]

        cal.fit(preds, outcomes)
        assert cal.is_fitted

        # Calibrated values should still be in (0, 1)
        for p in [0.1, 0.3, 0.5, 0.7, 0.9]:
            c = cal.calibrate(p)
            assert 0 < c < 1

    def test_calibrate_preserves_ordering(self):
        """Higher raw probabilities should still map to higher calibrated probs."""
        cal = PlattCalibrator()
        random.seed(42)
        n = 500
        preds = [random.uniform(0.1, 0.9) for _ in range(n)]
        outcomes = [1.0 if random.random() < p else 0.0 for p in preds]
        cal.fit(preds, outcomes)

        c1 = cal.calibrate(0.3)
        c2 = cal.calibrate(0.7)
        assert c2 > c1

    def test_too_few_samples(self):
        """Should not fit with < 20 samples."""
        cal = PlattCalibrator()
        cal.fit([0.5] * 10, [1.0] * 5 + [0.0] * 5)
        assert not cal.is_fitted

    def test_overconfident_model_corrected(self):
        """If model is overconfident, Platt should pull extremes toward center."""
        cal = PlattCalibrator()
        random.seed(42)
        n = 500
        # Model predicts extreme values but actual outcomes are less extreme
        preds = []
        outcomes = []
        for _ in range(n):
            true = random.choice([0.0, 1.0])
            # Overconfident: maps toward 0/1 too aggressively
            pred = 0.1 + 0.8 * true + random.gauss(0, 0.05)
            pred = max(0.01, min(0.99, pred))
            preds.append(pred)
            outcomes.append(true)

        cal.fit(preds, outcomes)
        # Calibrated 0.9 should still be high
        assert cal.calibrate(0.9) > 0.5
        # Calibrated 0.1 should still be low
        assert cal.calibrate(0.1) < 0.5


# ── Isotonic Calibrator Tests ─────────────────────────────────


class TestIsotonicCalibrator:
    def test_not_fitted_passthrough(self):
        cal = IsotonicCalibrator()
        assert cal.calibrate(0.7) == 0.7

    def test_fit_requires_enough_data(self):
        cal = IsotonicCalibrator()
        cal.fit([0.5] * 30, [1.0] * 15 + [0.0] * 15)
        assert not cal._fitted  # Needs >= 50

    def test_fit_and_calibrate(self):
        cal = IsotonicCalibrator()
        random.seed(42)
        n = 1000
        preds = [random.uniform(0.05, 0.95) for _ in range(n)]
        outcomes = [1.0 if random.random() < p else 0.0 for p in preds]
        cal.fit(preds, outcomes)
        assert cal._fitted

        c = cal.calibrate(0.5)
        assert 0 < c < 1

    def test_monotonicity(self):
        """Isotonic calibration should be monotonically increasing."""
        cal = IsotonicCalibrator()
        random.seed(42)
        n = 1000
        preds = [random.uniform(0.05, 0.95) for _ in range(n)]
        outcomes = [1.0 if random.random() < p else 0.0 for p in preds]
        cal.fit(preds, outcomes)

        calibrated = [cal.calibrate(p / 20) for p in range(1, 20)]
        for i in range(len(calibrated) - 1):
            assert calibrated[i + 1] >= calibrated[i] - 1e-6

    def test_calibration_improves_brier(self):
        """Calibration should not make Brier score worse (on training data)."""
        random.seed(42)
        n = 1000
        # Systematically overconfident model
        preds = []
        outcomes = []
        for _ in range(n):
            true = random.choice([0.0, 1.0])
            pred = 0.15 + 0.7 * true + random.gauss(0, 0.08)
            pred = max(0.02, min(0.98, pred))
            preds.append(pred)
            outcomes.append(true)

        raw_brier = brier_score(preds, outcomes)

        cal = PlattCalibrator()
        cal.fit(preds, outcomes)
        calibrated_preds = [cal.calibrate(p) for p in preds]
        cal_brier = brier_score(calibrated_preds, outcomes)

        # Calibration should improve or maintain Brier score
        assert cal_brier <= raw_brier + 0.01
