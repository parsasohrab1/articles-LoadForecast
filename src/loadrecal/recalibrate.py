"""Eleven split-conformal recalibration rules for day-ahead load intervals."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conformal import abs_residual_quantile


@dataclass
class IntervalResult:
    lo: np.ndarray
    hi: np.ndarray
    width: np.ndarray
    name: str


def _hour_scales(resid_train: np.ndarray, t_train: np.ndarray) -> np.ndarray:
    """Mean absolute training error per hour-of-day (length 24)."""
    hour = (t_train % 24).astype(int)
    scales = np.ones(24, dtype=float)
    for h in range(24):
        m = hour == h
        if m.any():
            scales[h] = max(float(np.nanmean(np.abs(resid_train[m]))), 1e-8)
    return scales


def fixed_conformal(
    y: np.ndarray,
    yhat: np.ndarray,
    t: np.ndarray,
    cal_mask: np.ndarray,
    test_mask: np.ndarray,
    alpha: float = 0.1,
    hour_scale: bool = False,
    train_resid: np.ndarray | None = None,
    t_train: np.ndarray | None = None,
) -> IntervalResult:
    resid = y - yhat
    scales = np.ones(24)
    if hour_scale:
        assert train_resid is not None and t_train is not None
        scales = _hour_scales(train_resid, t_train)
    hour = (t % 24).astype(int)
    scored = np.abs(resid[cal_mask]) / scales[hour[cal_mask]]
    q = abs_residual_quantile(scored[np.isfinite(scored)], alpha)
    half = q * scales[hour]
    lo = yhat - half
    hi = yhat + half
    name = "fixed_hour_scaled" if hour_scale else "fixed"
    return IntervalResult(lo=lo, hi=hi, width=2 * half, name=name)


def rolling_conformal(
    y: np.ndarray,
    yhat: np.ndarray,
    t: np.ndarray,
    test_mask: np.ndarray,
    window_hours: int = 90 * 24,
    alpha: float = 0.1,
    hour_scale: bool = False,
    train_resid: np.ndarray | None = None,
    t_train: np.ndarray | None = None,
    delay_hours: int = 48,
) -> IntervalResult:
    """Rolling window; intervals for day d use residuals only up to end of day d-2."""
    n = len(y)
    resid = y - yhat
    scales = np.ones(24)
    if hour_scale:
        assert train_resid is not None and t_train is not None
        scales = _hour_scales(train_resid, t_train)
    hour = (t % 24).astype(int)
    lo = np.full(n, np.nan)
    hi = np.full(n, np.nan)
    idx = np.where(test_mask)[0]
    for i in idx:
        end = i - delay_hours + 1
        start = max(0, end - window_hours)
        if end <= start:
            continue
        scored = np.abs(resid[start:end]) / scales[hour[start:end]]
        scored = scored[np.isfinite(scored)]
        if len(scored) < 24:
            continue
        q = abs_residual_quantile(scored, alpha)
        half = q * scales[hour[i]]
        lo[i] = yhat[i] - half
        hi[i] = yhat[i] + half
    name = "rolling_hour_scaled" if hour_scale else "rolling"
    return IntervalResult(lo=lo, hi=hi, width=hi - lo, name=name)


def adaptive_conformal(
    y: np.ndarray,
    yhat: np.ndarray,
    t: np.ndarray,
    test_start: int,
    alpha0: float = 0.1,
    gamma: float = 0.02,
    hour_scale: bool = False,
    train_resid: np.ndarray | None = None,
    t_train: np.ndarray | None = None,
    delay_hours: int = 48,
    cal_resid: np.ndarray | None = None,
    cal_t: np.ndarray | None = None,
) -> IntervalResult:
    """Daily delayed adaptive conformal inference (ACI-style level update)."""
    n = len(y)
    resid = y - yhat
    scales = np.ones(24)
    if hour_scale:
        assert train_resid is not None and t_train is not None
        scales = _hour_scales(train_resid, t_train)
    hour = (t % 24).astype(int)
    # initialise quantile from calibration residuals if given
    if cal_resid is not None and cal_t is not None:
        scored0 = np.abs(cal_resid) / scales[(cal_t % 24).astype(int)]
        q = abs_residual_quantile(scored0[np.isfinite(scored0)], alpha0)
    else:
        scored0 = np.abs(resid[:test_start]) / scales[hour[:test_start]]
        q = abs_residual_quantile(scored0[np.isfinite(scored0)], alpha0)

    lo = np.full(n, np.nan)
    hi = np.full(n, np.nan)
    alpha = float(alpha0)
    # process day by day from test_start
    day0 = test_start // 24
    day_last = (n - 1) // 24
    for d in range(day0, day_last + 1):
        s = d * 24
        e = min(n, s + 24)
        half = q * scales[hour[s:e]]
        lo[s:e] = yhat[s:e] - half
        hi[s:e] = yhat[s:e] + half
        # update using day d-2 misses (delayed)
        upd_day = d - 2
        if upd_day >= day0:
            us = upd_day * 24
            ue = min(n, us + 24)
            if ue > us and np.isfinite(lo[us:ue]).all():
                miss = np.mean((y[us:ue] < lo[us:ue]) | (y[us:ue] > hi[us:ue]))
                alpha = float(np.clip(alpha + gamma * (alpha0 - miss), 1e-4, 0.5))
                # rebuild q from recent scored residuals with new alpha
                end = us + 24 - delay_hours + delay_hours  # end of upd day
                start = max(0, end - 90 * 24)
                scored = np.abs(resid[start:end]) / scales[hour[start:end]]
                scored = scored[np.isfinite(scored)]
                if len(scored) >= 24:
                    q = abs_residual_quantile(scored, alpha)
    name = f"adaptive_scaled_g{gamma}" if hour_scale else f"adaptive_g{gamma}"
    return IntervalResult(lo=lo, hi=hi, width=hi - lo, name=name)


RULE_NAMES = [
    "fixed",
    "fixed_hour_scaled",
    "rolling",
    "rolling_hour_scaled",
    "adaptive_g0.02",
    "adaptive_g0.05",
    "adaptive_scaled_g0.02",
    "adaptive_scaled_g0.05",
]
