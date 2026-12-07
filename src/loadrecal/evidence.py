"""Real-data evidence runner for LoadRecal (UCI ElectricityLoadDiagrams)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import chronological_masks, download_uci, load_hourly
from .forecast import fit_ridge, naive_24, predict_ridge
from .metrics import by_hour, summarise
from .recalibrate import adaptive_conformal, fixed_conformal, rolling_conformal


def _client_run(y: np.ndarray, t_idx: pd.DatetimeIndex, masks: dict, use_ridge: bool = True) -> dict:
    t = np.arange(len(y))
    fit_m, cal_m, test_m = masks["fit"], masks["cal"], masks["test"]
    if use_ridge:
        model = fit_ridge(y[fit_m], t[fit_m])
        # predict on full series using lagged features from full y
        yhat = predict_ridge(model, y, t)
    else:
        yhat = naive_24(y)

    train_resid = y[fit_m] - yhat[fit_m]
    results = {}
    # fixed
    for hs in (False, True):
        r = fixed_conformal(
            y, yhat, t, cal_m, test_m, hour_scale=hs, train_resid=train_resid, t_train=t[fit_m]
        )
        results[r.name] = r
    # rolling
    for hs in (False, True):
        r = rolling_conformal(
            y, yhat, t, test_m, hour_scale=hs, train_resid=train_resid, t_train=t[fit_m]
        )
        results[r.name] = r
    # adaptive
    for g, hs in ((0.02, False), (0.05, False), (0.02, True), (0.05, True)):
        r = adaptive_conformal(
            y,
            yhat,
            t,
            test_start=int(np.where(test_m)[0][0]),
            gamma=g,
            hour_scale=hs,
            train_resid=train_resid,
            t_train=t[fit_m],
            cal_resid=y[cal_m] - yhat[cal_m],
            cal_t=t[cal_m],
        )
        results[r.name] = r

    mean_load = float(np.nanmean(y[test_m]))
    mae = float(np.nanmean(np.abs(y[test_m] - yhat[test_m])) / max(mean_load, 1e-8))
    out = {"mae_rel": mae, "mean_load": mean_load, "rules": {}}
    for name, r in results.items():
        s = summarise(y[test_m], r.lo[test_m], r.hi[test_m], mean_load)
        s["coverage_by_hour"] = by_hour(y[test_m], r.lo[test_m], r.hi[test_m], t[test_m])
        # monthly coverage
        month_labels = pd.DatetimeIndex(t_idx[test_m]).strftime("%Y-%m").to_numpy()
        month_cov = {}
        for m in np.unique(month_labels):
            sel = month_labels == m
            yy, lo, hi = y[test_m][sel], r.lo[test_m][sel], r.hi[test_m][sel]
            ok = np.isfinite(yy) & np.isfinite(lo) & np.isfinite(hi)
            if ok.any():
                month_cov[str(m)] = float(np.mean((yy[ok] >= lo[ok]) & (yy[ok] <= hi[ok])))
        s["coverage_by_month"] = month_cov
        worst_month = min(month_cov.values()) if month_cov else None
        s["worst_month_coverage"] = worst_month
        out["rules"][name] = s
    return out


def run_evidence(
    max_clients: int = 40,
    out_dir: Path | None = None,
    root: Path | None = None,
) -> dict:
    root = root or Path(__file__).resolve().parents[2]
    out_dir = Path(out_dir or (root / "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw = root / "data" / "raw"
    txt = download_uci(raw)
    hourly, clients = load_hourly(txt, max_clients=max_clients)
    # restrict to study window
    hourly = hourly.loc["2012-01-01":"2014-12-31"]
    masks = chronological_masks(hourly.index)

    client_rows = []
    for c in clients:
        y = hourly[c].to_numpy(dtype=float)
        if np.isnan(y).mean() > 0.05:
            continue
        y = np.nan_to_num(y, nan=float(np.nanmedian(y)))
        row = _client_run(y, hourly.index, masks, use_ridge=True)
        row["client"] = c
        client_rows.append(row)
        print(f"client {c}: mae={row['mae_rel']:.3f} fixed_cov={row['rules']['fixed']['coverage']:.3f}")

    # aggregate
    rule_names = list(client_rows[0]["rules"])
    summary = {"n_clients": len(client_rows), "data": "UCI ElectricityLoadDiagrams20112014", "doi": "10.24432/C58C86", "rules": {}}
    for rn in rule_names:
        covs = [r["rules"][rn]["coverage"] for r in client_rows]
        widths = [r["rules"][rn]["mean_width_rel"] for r in client_rows]
        scores = [r["rules"][rn]["interval_score_rel"] for r in client_rows]
        within2 = float(np.mean([abs(c - 0.9) <= 0.02 for c in covs]))
        summary["rules"][rn] = {
            "mean_coverage": float(np.mean(covs)),
            "p10_coverage": float(np.percentile(covs, 10)),
            "p90_coverage": float(np.percentile(covs, 90)),
            "share_within_2pts": within2,
            "median_width_rel": float(np.median(widths)),
            "median_interval_score_rel": float(np.median(scores)),
        }

    # hour curve for fixed vs scaled adaptive
    hour_fixed = np.zeros(24)
    hour_scaled = np.zeros(24)
    for h in range(24):
        vals_f, vals_s = [], []
        for r in client_rows:
            cf = r["rules"]["fixed"].get("coverage_by_hour", {})
            cs = r["rules"]["adaptive_scaled_g0.02"].get("coverage_by_hour", {})
            if h in cf:
                vals_f.append(cf[h])
            if h in cs:
                vals_s.append(cs[h])
        hour_fixed[h] = float(np.mean(vals_f)) if vals_f else np.nan
        hour_scaled[h] = float(np.mean(vals_s)) if vals_s else np.nan
    summary["hour_coverage_fixed"] = hour_fixed.tolist()
    summary["hour_coverage_adaptive_scaled"] = hour_scaled.tolist()
    summary["mae_rel_median"] = float(np.median([r["mae_rel"] for r in client_rows]))

    evidence = {"summary": summary, "clients": client_rows}
    (out_dir / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    # figures
    _plot_coverage_box(client_rows, fig_dir / "f2_coverage_clients.png")
    _plot_hour(hour_fixed, hour_scaled, fig_dir / "f4_hour_coverage.png")
    _plot_rule_table(summary, fig_dir / "f_summary_bars.png")

    (out_dir / "EVIDENCE.md").write_text(
        _evidence_md(summary, max_clients=len(client_rows)), encoding="utf-8"
    )
    print("Wrote", out_dir / "evidence.json")
    return evidence


def _plot_coverage_box(client_rows, path: Path) -> None:
    rules = ["fixed", "rolling", "adaptive_g0.02", "adaptive_scaled_g0.02"]
    data = [[r["rules"][rn]["coverage"] for r in client_rows] for rn in rules]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.boxplot(data, tick_labels=rules, showfliers=False)
    ax.axhline(0.9, ls="--", color="gray")
    ax.set_ylabel("Test coverage")
    ax.set_title("Coverage across clients")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_hour(fixed, scaled, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(24), fixed, label="fixed")
    ax.plot(range(24), scaled, label="adaptive scaled γ=0.02")
    ax.axhline(0.9, ls="--", color="gray")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean coverage")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_rule_table(summary, path: Path) -> None:
    rules = list(summary["rules"])
    cov = [summary["rules"][r]["mean_coverage"] for r in rules]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(range(len(rules)), cov)
    ax.set_xticks(range(len(rules)))
    ax.set_xticklabels(rules, rotation=30, ha="right")
    ax.axhline(0.9, ls="--", color="gray")
    ax.set_ylabel("Mean coverage")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _evidence_md(summary: dict, max_clients: int) -> str:
    fixed = summary["rules"]["fixed"]
    ada = summary["rules"]["adaptive_scaled_g0.02"]
    return f"""# LoadRecal real-data evidence

- **Data:** UCI ElectricityLoadDiagrams20112014 (DOI 10.24432/C58C86), CC BY 4.0
- **Clients analysed:** {max_clients} (continuously active filter; subset for runtime)
- **Split:** fit 2012 · calibration 2013H1 · test 2013H2–2014
- **Median relative MAE (ridge):** {summary['mae_rel_median']:.3f}

| Rule | Mean coverage | Share within ±2 pts of 90% | Median rel. width |
|---|---:|---:|---:|
| fixed | {fixed['mean_coverage']:.3f} | {fixed['share_within_2pts']:.3f} | {fixed['median_width_rel']:.3f} |
| adaptive scaled γ=0.02 | {ada['mean_coverage']:.3f} | {ada['share_within_2pts']:.3f} | {ada['median_width_rel']:.3f} |

Hour-of-day coverage range (fixed): {min(summary['hour_coverage_fixed']):.3f}–{max(summary['hour_coverage_fixed']):.3f};
adaptive scaled: {min(summary['hour_coverage_adaptive_scaled']):.3f}–{max(summary['hour_coverage_adaptive_scaled']):.3f}.
"""
