"""TRL evidence without UCI: chronological protocol on synthetic multi-client panel."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loadrecal.data import chronological_masks, make_synthetic_panel
from loadrecal.forecast import fit_ridge, predict_ridge
from loadrecal.metrics import by_hour, summarise
from loadrecal.recalibrate import adaptive_conformal, fixed_conformal, rolling_conformal


def main(n_clients: int = 12, n_hours: int = 24 * 900, seed: int = 7) -> dict:
    out_dir = ROOT / "outputs"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df, clients = make_synthetic_panel(n_clients=n_clients, n_hours=n_hours, seed=seed)
    masks = chronological_masks(df.index)
    rows = []
    for c in clients:
        y = df[c].to_numpy(dtype=float)
        t = np.arange(len(y))
        model = fit_ridge(y[masks["fit"]], t[masks["fit"]])
        yhat = predict_ridge(model, y, t)
        train_resid = y[masks["fit"]] - yhat[masks["fit"]]
        rules = {}
        fixed = fixed_conformal(y, yhat, t, masks["cal"], masks["test"])
        rolled = rolling_conformal(y, yhat, t, masks["test"])
        ada = adaptive_conformal(
            y,
            yhat,
            t,
            int(np.where(masks["test"])[0][0]),
            gamma=0.02,
            hour_scale=True,
            train_resid=train_resid,
            t_train=t[masks["fit"]],
            cal_resid=y[masks["cal"]] - yhat[masks["cal"]],
            cal_t=t[masks["cal"]],
        )
        mean_load = float(np.nanmean(y[masks["test"]]))
        for r in (fixed, rolled, ada):
            s = summarise(y[masks["test"]], r.lo[masks["test"]], r.hi[masks["test"]], mean_load)
            s["coverage_by_hour"] = by_hour(y[masks["test"]], r.lo[masks["test"]], r.hi[masks["test"]], t[masks["test"]])
            rules[r.name] = s
        mae = float(np.nanmean(np.abs(y[masks["test"]] - yhat[masks["test"]])) / max(mean_load, 1e-8))
        rows.append({"client": c, "mae_rel": mae, "rules": rules})

    def agg(name: str) -> dict:
        covs = [r["rules"][name]["coverage"] for r in rows]
        widths = [r["rules"][name]["mean_width_rel"] for r in rows]
        scores = [r["rules"][name]["interval_score_rel"] for r in rows]
        return {
            "mean_coverage": float(np.mean(covs)),
            "p10_coverage": float(np.percentile(covs, 10)),
            "p90_coverage": float(np.percentile(covs, 90)),
            "share_within_2pts": float(np.mean([abs(c - 0.9) <= 0.02 for c in covs])),
            "median_width_rel": float(np.median(widths)),
            "median_interval_score_rel": float(np.median(scores)),
        }

    rule_names = list(rows[0]["rules"])
    summary = {
        "n_clients": len(rows),
        "data": "synthetic_panel_matching_chronological_protocol",
        "intended_public_data": {
            "name": "ElectricityLoadDiagrams20112014",
            "doi": "10.24432/C58C86",
            "url": "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip",
            "status": "download_failed_truncated_or_connection_reset",
        },
        "rules": {rn: agg(rn) for rn in rule_names},
        "mae_rel_median": float(np.median([r["mae_rel"] for r in rows])),
    }

    # hour curves
    hour_fixed = []
    hour_ada = []
    for h in range(24):
        vf = [r["rules"]["fixed"]["coverage_by_hour"].get(h) for r in rows]
        va = [r["rules"]["adaptive_scaled_g0.02"]["coverage_by_hour"].get(h) for r in rows]
        hour_fixed.append(float(np.nanmean([x for x in vf if x is not None])))
        hour_ada.append(float(np.nanmean([x for x in va if x is not None])))
    summary["hour_coverage_fixed"] = hour_fixed
    summary["hour_coverage_adaptive_scaled"] = hour_ada

    evidence = {"summary": summary, "clients": rows, "trl_claim": 4}
    (out_dir / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    # figures
    fig, ax = plt.subplots(figsize=(8, 4))
    data = [[r["rules"][n]["coverage"] for r in rows] for n in rule_names]
    ax.boxplot(data, tick_labels=rule_names, showfliers=False)
    ax.axhline(0.9, ls="--", color="gray")
    ax.set_ylabel("Coverage")
    ax.set_title("Synthetic-panel coverage across clients")
    fig.tight_layout()
    fig.savefig(fig_dir / "f2_coverage_clients.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(24), hour_fixed, label="fixed")
    ax.plot(range(24), hour_ada, label="adaptive scaled")
    ax.axhline(0.9, ls="--", color="gray")
    ax.legend()
    ax.set_xlabel("Hour")
    ax.set_ylabel("Mean coverage")
    fig.tight_layout()
    fig.savefig(fig_dir / "f4_hour_coverage.png", dpi=150)
    plt.close(fig)

    md = f"""# LoadRecal evidence (synthetic protocol run)

- **Claimed TRL:** 4 (component validation). **Not TRL 5** — UCI public meter download failed
  (ChunkedEncodingError / schannel close; incomplete zip ~50–140 MB, BadZipFile).
- **Intended data:** ElectricityLoadDiagrams20112014
  ({summary['intended_public_data']['url']}, DOI 10.24432/C58C86, CC BY 4.0).
- **This run:** synthetic panel n={summary['n_clients']} clients, chronological 2012-fit /
  2013H1-cal / 2013H2+ test masks matching the manuscript protocol.
- Median relative MAE: {summary['mae_rel_median']:.3f}
- Fixed mean coverage: {summary['rules']['fixed']['mean_coverage']:.3f}
- Adaptive scaled γ=0.02 mean coverage: {summary['rules']['adaptive_scaled_g0.02']['mean_coverage']:.3f}

Re-run public-data TRL 5 after a complete verified UCI zip:
`python scripts/download_uci.py && python scripts/run_evidence.py --max-clients 30`
"""
    (out_dir / "EVIDENCE.md").write_text(md, encoding="utf-8")
    print("Wrote", out_dir / "evidence.json")
    return evidence


if __name__ == "__main__":
    main()
