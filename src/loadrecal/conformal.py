"""Finite-sample split-conformal quantiles for absolute residuals."""
from __future__ import annotations

import numpy as np


def abs_residual_quantile(residuals: np.ndarray, alpha: float = 0.1) -> float:
    """Half-width = ceil((n+1)(1-alpha))-th ordered |residual| (finite always)."""
    r = np.abs(np.asarray(residuals, dtype=float))
    r = r[np.isfinite(r)]
    n = len(r)
    if n == 0:
        return float("nan")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(np.sort(r)[k - 1])


def cover(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return (y >= lo) & (y <= hi)
