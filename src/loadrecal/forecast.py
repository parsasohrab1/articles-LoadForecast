"""Point forecasters used by the recalibration study."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


def _design(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Features available at least 24 h before the target hour."""
    n = len(y)
    hour = (t % 24).astype(int)
    dow = ((t // 24) % 7).astype(int)
    weekend = (dow >= 5).astype(float)
    # annual Fourier on day-of-year proxy
    day = (t // 24).astype(float)
    ang = 2.0 * np.pi * day / 365.25
    X = np.column_stack(
        [
            np.roll(y, 24),
            np.roll(y, 48),
            np.roll(y, 168),
            _rolling_mean_lag24(y, 24),
            np.sin(ang),
            np.cos(ang),
            weekend,
        ]
    )
    # hour-of-day one-hot (23 cols; hour 0 baseline)
    for h in range(1, 24):
        X = np.column_stack([X, (hour == h).astype(float)])
    # invalidate first 168 hours (weekly lag)
    X[:168] = np.nan
    return X


def _rolling_mean_lag24(y: np.ndarray, window: int) -> np.ndarray:
    """Mean of the 24 hours ending one day earlier (lag 24..47)."""
    out = np.full_like(y, np.nan, dtype=float)
    csum = np.cumsum(np.insert(y.astype(float), 0, 0.0))
    for i in range(47, len(y)):
        out[i] = (csum[i - 23] - csum[i - 47]) / 24.0
    return out


def fit_ridge(y_train: np.ndarray, t_train: np.ndarray, alpha: float = 1.0) -> Ridge:
    X = _design(y_train, t_train)
    mask = np.isfinite(X).all(1) & np.isfinite(y_train)
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(X[mask], y_train[mask])
    return model


def predict_ridge(model: Ridge, y: np.ndarray, t: np.ndarray) -> np.ndarray:
    X = _design(y, t)
    pred = np.full(len(y), np.nan)
    mask = np.isfinite(X).all(1)
    pred[mask] = model.predict(X[mask])
    return pred


def naive_24(y: np.ndarray) -> np.ndarray:
    pred = np.roll(y.astype(float), 24)
    pred[:24] = np.nan
    return pred
