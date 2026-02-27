"""Probability calibration via Platt scaling and isotonic regression.

Raw model probabilities are often not well-calibrated:
- A model might predict 70% but the event only happens 60% of the time.
- Platt scaling fits a sigmoid to map raw probs → calibrated probs.
- Isotonic regression is non-parametric and fits a monotone step function.

For prediction markets, good calibration is critical because:
1. Edge = model_prob - market_prob, so miscalibrated probs = false edges
2. Kelly criterion assumes accurate probability estimates
"""

from __future__ import annotations

import math

import numpy as np


class PlattCalibrator:
    """Platt scaling: fits P(y=1|f) = 1 / (1 + exp(A*f + B))

    Simple, robust, works well with ~100+ samples.
    """

    def __init__(self):
        self.a: float = -1.0  # Default: identity mapping
        self.b: float = 0.0
        self._fitted = False

    def fit(self, predictions: list[float], outcomes: list[float]) -> None:
        """Fit Platt scaling parameters from historical predictions and outcomes.

        Args:
            predictions: Model-output probabilities (0-1).
            outcomes: Actual results (1.0 for win, 0.0 for loss).
        """
        if len(predictions) < 20:
            return

        # Convert probabilities to logits for Platt scaling
        logits = []
        valid_outcomes = []
        for p, o in zip(predictions, outcomes):
            p_clipped = max(0.001, min(0.999, p))
            logits.append(math.log(p_clipped / (1.0 - p_clipped)))
            valid_outcomes.append(o)

        if not logits:
            return

        X = np.array(logits, dtype=np.float64)
        y = np.array(valid_outcomes, dtype=np.float64)

        # Gradient descent for Platt parameters A, B
        # Minimize: sum(-y*log(sigma) - (1-y)*log(1-sigma)) where sigma = 1/(1+exp(A*f+B))
        a, b = -1.0, 0.0
        lr = 0.01

        for _ in range(1000):
            z = a * X + b
            sigma = 1.0 / (1.0 + np.exp(-z))
            sigma = np.clip(sigma, 1e-7, 1.0 - 1e-7)

            grad_a = np.mean((sigma - y) * X)
            grad_b = np.mean(sigma - y)

            a -= lr * grad_a
            b -= lr * grad_b

        self.a = float(a)
        self.b = float(b)
        self._fitted = True

    def calibrate(self, prob: float) -> float:
        """Apply Platt scaling to a raw probability."""
        if not self._fitted:
            return prob

        # Convert prob to logit
        p_clipped = max(0.001, min(0.999, prob))
        logit = math.log(p_clipped / (1.0 - p_clipped))

        # Apply Platt transform
        z = self.a * logit + self.b
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        else:
            ex = math.exp(z)
            return ex / (1.0 + ex)

    @property
    def is_fitted(self) -> bool:
        return self._fitted


class IsotonicCalibrator:
    """Isotonic regression calibrator (non-parametric).

    Fits a monotonically increasing step function from predictions to calibrated probs.
    More flexible than Platt but needs more data (~500+ samples).
    """

    def __init__(self):
        self._x_thresholds: list[float] = []
        self._y_values: list[float] = []
        self._fitted = False

    def fit(self, predictions: list[float], outcomes: list[float]) -> None:
        """Fit isotonic regression using Pool Adjacent Violators Algorithm (PAVA)."""
        if len(predictions) < 50:
            return

        # Sort by prediction
        pairs = sorted(zip(predictions, outcomes))
        x_sorted = [p[0] for p in pairs]
        y_sorted = [p[1] for p in pairs]

        # Bin into groups of ~20 for robustness
        bin_size = max(1, len(x_sorted) // 50)
        x_bins = []
        y_bins = []

        for i in range(0, len(x_sorted), bin_size):
            chunk_x = x_sorted[i:i + bin_size]
            chunk_y = y_sorted[i:i + bin_size]
            x_bins.append(sum(chunk_x) / len(chunk_x))
            y_bins.append(sum(chunk_y) / len(chunk_y))

        # PAVA: ensure monotonicity
        n = len(y_bins)
        result = list(y_bins)
        i = 0
        while i < n - 1:
            if result[i] > result[i + 1]:
                # Pool these two
                avg = (result[i] + result[i + 1]) / 2.0
                result[i] = avg
                result[i + 1] = avg
                # Check backward
                while i > 0 and result[i - 1] > result[i]:
                    avg = (result[i - 1] + result[i]) / 2.0
                    result[i - 1] = avg
                    result[i] = avg
                    i -= 1
            i += 1

        self._x_thresholds = x_bins
        self._y_values = result
        self._fitted = True

    def calibrate(self, prob: float) -> float:
        """Apply isotonic calibration via linear interpolation."""
        if not self._fitted or not self._x_thresholds:
            return prob

        # Clamp to range
        if prob <= self._x_thresholds[0]:
            return self._y_values[0]
        if prob >= self._x_thresholds[-1]:
            return self._y_values[-1]

        # Linear interpolation between nearest bins
        for i in range(len(self._x_thresholds) - 1):
            if self._x_thresholds[i] <= prob <= self._x_thresholds[i + 1]:
                x_range = self._x_thresholds[i + 1] - self._x_thresholds[i]
                if x_range == 0:
                    return self._y_values[i]
                t = (prob - self._x_thresholds[i]) / x_range
                return self._y_values[i] + t * (self._y_values[i + 1] - self._y_values[i])

        return prob


def brier_score(predictions: list[float], outcomes: list[float]) -> float:
    """Brier score: mean squared error of probabilistic predictions.

    Range: 0 (perfect) to 1 (worst).
    Coin flip baseline: 0.25.
    Good sports model: < 0.22.
    """
    if not predictions:
        return 1.0
    return sum((p - o) ** 2 for p, o in zip(predictions, outcomes)) / len(predictions)


def calibration_curve(
    predictions: list[float], outcomes: list[float], n_bins: int = 10
) -> list[dict[str, float]]:
    """Compute calibration curve (reliability diagram data).

    Returns list of {bin_center, predicted_avg, actual_avg, count} dicts.
    """
    bins: list[dict[str, float]] = []
    bin_width = 1.0 / n_bins

    for i in range(n_bins):
        lo = i * bin_width
        hi = (i + 1) * bin_width
        center = (lo + hi) / 2.0

        in_bin = [(p, o) for p, o in zip(predictions, outcomes) if lo <= p < hi]
        if not in_bin:
            continue

        pred_avg = sum(p for p, _ in in_bin) / len(in_bin)
        actual_avg = sum(o for _, o in in_bin) / len(in_bin)

        bins.append({
            "bin_center": center,
            "predicted_avg": pred_avg,
            "actual_avg": actual_avg,
            "count": float(len(in_bin)),
        })

    return bins
