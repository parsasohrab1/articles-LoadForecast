"""Coverage, width and interval score summaries."""
from __future__ import annotations

import numpy as np


def interval_score(y, lo, hi, alpha: float = 0.1) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    width = hi - lo
    below = (lo - y) * (y < lo)
    above = (y - hi) * (y > hi)
    return width + (2.0 / alpha) * (below + above)


def summarise(y, lo, hi, mean_load: float, alpha: float = 0.1) -> dict:
    m = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    if m.sum() == 0:
        return {"n": 0}
    y, lo, hi = y[m], lo[m], hi[m]
    cov = float(np.mean((y >= lo) & (y <= hi)))
    width = float(np.mean(hi - lo) / max(mean_load, 1e-8))
    iscore = float(np.mean(interval_score(y, lo, hi, alpha) / max(mean_load, 1e-8)))
    return {"n": int(m.sum()), "coverage": cov, "mean_width_rel": width, "interval_score_rel": iscore}


def by_hour(y, lo, hi, t) -> dict[int, float]:
    hour = (np.asarray(t) % 24).astype(int)
    m = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    out = {}
    for h in range(24):
        sel = m & (hour == h)
        if sel.any():
            out[h] = float(np.mean((y[sel] >= lo[sel]) & (y[sel] <= hi[sel])))
    return out
