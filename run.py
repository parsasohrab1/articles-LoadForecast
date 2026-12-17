#!/usr/bin/env python3
"""Regenerate results.json and figures from OPSD data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from loadforecast.pipeline import write_results


def main() -> None:
    out = write_results()
    print(out["maturity_claim"])
    h = out["temporal_heldout"]
    print(
        "heldout",
        f"n={h['n']}",
        f"MAE={h['mae']:.1f}",
        f"MAPE={h['mape']:.2f}%",
        f"coverage={h['interval_coverage']:.3f}",
    )
    _write_figures(out)


def _write_figures(out: dict) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
    except ImportError:
        return

    from loadforecast.pipeline import DATA_PATH, N_ROWS, _engineer_targets, _load_raw, _train_window
    from sklearn.ensemble import HistGradientBoostingRegressor

    raw = _load_raw()
    s = _engineer_targets(raw, "DE", "da")
    te, fit_sl, cal_sl = _train_window(s)
    cols = ["lag1", "lag2", "lag24", "lag168", "da", "hour", "dow"]
    X = s[cols].to_numpy(dtype=float)
    y = s["y"].to_numpy(dtype=float)
    model = HistGradientBoostingRegressor(
        max_iter=120, learning_rate=0.08, max_depth=6, random_state=42
    )
    model.fit(X[fit_sl], y[fit_sl])
    pred_te = model.predict(X[te])
    y_te = y[te]
    h = out["temporal_heldout"]

    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)

    labels = ["Model", "Lag-24h", "ENTSO-E DA"]
    maes = [
        h["mae"],
        h["baseline_lag24_mae"],
        h["baseline_entsoe_da_mae"],
    ]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(labels, maes, color=["#2563eb", "#94a3b8", "#94a3b8"])
    ax.set_ylabel("MAE (MW)")
    ax.set_title("Germany held-out hourly load")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_baselines.png", dpi=120)
    plt.close(fig)

    n_show = 24 * 14
    ts = s["ts"].iloc[te].iloc[-n_show:]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(ts, y_te[-n_show:], label="Actual", lw=1)
    ax.plot(ts, pred_te[-n_show:], label="Forecast", lw=1)
    ax.legend(loc="upper right")
    ax.set_ylabel("MW")
    ax.set_title("Last two weeks of held-out window")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_de_fortnight.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()