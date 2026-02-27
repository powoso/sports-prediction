"""Tests for probability calibration (Platt scaling, isotonic, Brier score)."""

import random

import pytest

from models.calibration import (
    PlattCalibrator,
    IsotonicCalibrator,
    brier_score,
    calibration_curve,
)


class TestBrierScore:
    def test_perfect_predictions(self):
        preds = [1.0, 0.0, 1.0, 0.0]
        outs = [1.0, 0.0, 1.0, 0.0]
        assert brier_score(preds, outs) == pytest.approx(0.0)

    def test_worst_predictions(self):
        preds = [1.0, 0.0]
        outs = [0.0, 1.0]
        assert brier_score(preds, outs) == pytest.approx(1.0)

    def test_coin_flip_baseline(self):
        preds = [0.5] * 100
        outs = [1.0] * 50 + [0.0] * 50
        assert brier_score(preds, outs) == pytest.approx(0.25)

    def test_better_than_coinflip(self):
        rng = random.Random(42)
        outs = [float(rng.random() > 0.5) for _ in range(500)]
        preds = [0.3 + 0.4 * o + rng.gauss(0, 0.05) for o in outs]
        preds = [max(0.01, min(0.99, p)) for p in preds]
        bs = brier_score(preds, outs)
        assert bs < 0.25

    def test_empty_returns_one(self):
        assert brier_score([], []) == 1.0


class TestCalibrationCurve:
    def test_returns_correct_bins(self):
        preds = [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]
        outs = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        curve = calibration_curve(preds, outs, n_bins=5)
        assert len(curve) > 0
        for c in curve:
            assert "bin_center" in c
            assert "predicted_avg" in c
            assert "actual_avg" in c
            assert "count" in c

    def test_perfect_calibration(self):
        rng = random.Random(123)
        preds = []
        outs = []
        for _ in range(1000):
            p = rng.random()
            o = 1.0 if rng.random() < p else 0.0
            preds.append(p)
            outs.append(o)
        curve = calibration_curve(preds, outs, n_bins=10)
        for c in curve:
            assert abs(c["predicted_avg"] - c["actual_avg"]) < 0.15


class TestPlattCalibrator:
    def test_unfitted_returns_identity(self):
        cal = PlattCalibrator()
        assert cal.calibrate(0.7) == 0.7

    def test_fit_and_calibrate(self):
        rng = random.Random(42)
        preds = [rng.random() for _ in range(200)]
        outs = [1.0 if p > 0.5 else 0.0 for p in preds]
        cal = PlattCalibrator()
        cal.fit(preds, outs)
        assert cal.is_fitted
        result = cal.calibrate(0.7)
        assert 0.0 < result < 1.0

    def test_preserves_ordering(self):
        rng = random.Random(42)
        preds = [rng.random() for _ in range(200)]
        outs = [1.0 if p > 0.5 else 0.0 for p in preds]
        cal = PlattCalibrator()
        cal.fit(preds, outs)
        c1 = cal.calibrate(0.3)
        c2 = cal.calibrate(0.7)
        assert c2 > c1

    def test_too_few_samples_skips_fit(self):
        cal = PlattCalibrator()
        cal.fit([0.5] * 10, [1.0] * 10)
        assert not cal.is_fitted


class TestIsotonicCalibrator:
    def test_unfitted_returns_identity(self):
        cal = IsotonicCalibrator()
        assert cal.calibrate(0.6) == 0.6

    def test_fit_and_calibrate(self):
        rng = random.Random(99)
        preds = sorted([rng.random() for _ in range(200)])
        outs = [1.0 if p > 0.5 else 0.0 for p in preds]
        cal = IsotonicCalibrator()
        cal.fit(preds, outs)
        result = cal.calibrate(0.7)
        assert 0.0 <= result <= 1.0

    def test_monotonic_output(self):
        rng = random.Random(99)
        preds = sorted([rng.random() for _ in range(200)])
        outs = [1.0 if p > 0.5 else 0.0 for p in preds]
        cal = IsotonicCalibrator()
        cal.fit(preds, outs)
        vals = [cal.calibrate(x / 20.0) for x in range(1, 20)]
        for i in range(len(vals) - 1):
            assert vals[i + 1] >= vals[i] - 0.01

    def test_too_few_samples_skips_fit(self):
        cal = IsotonicCalibrator()
        cal.fit([0.5] * 30, [1.0] * 30)
        assert not cal._fitted
