"""Symmetric split-conformal intervals in the target's original units."""
import math
from fractions import Fraction

import numpy as np


def calibrate(actual, predicted, alpha=0.10):
    y, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not y.size or not 0 < alpha < 1:
        raise ValueError("Expected aligned nonempty vectors and 0 < alpha < 1")
    residuals = np.abs(y - p)
    if not np.isfinite(residuals).all():
        raise ValueError("Non-finite calibration residual")
    k = math.ceil((len(y) + 1) * (1 - Fraction(str(alpha))))
    q = float(np.partition(residuals, k - 1)[k - 1]) if k <= len(y) else math.inf
    return k, q


def intervals(predicted, q):
    p = np.asarray(predicted, dtype=float)
    if np.isnan(q) or q < 0 or not np.isfinite(p).all():
        raise ValueError("Invalid prediction or conformal radius")
    return p - q, p + q


def verify_identity(metadata, expected):
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("Model, dataset or split fingerprint mismatch")
