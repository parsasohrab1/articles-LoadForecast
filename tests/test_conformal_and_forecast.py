import numpy as np
import pandas as pd
from loadrecal.conformal import abs_residual_quantile, cover
from loadrecal.data import chronological_masks, make_synthetic_panel
from loadrecal.forecast import fit_ridge, naive_24, predict_ridge
from loadrecal.metrics import interval_score, summarise
from loadrecal.recalibrate import adaptive_conformal, fixed_conformal, rolling_conformal


def test_quantile_finite_sample_rank():
    r = np.arange(1, 11, dtype=float)
    # n=10, alpha=0.1 -> ceil(11*0.9)=10 -> largest
    assert abs_residual_quantile(r, 0.1) == 10.0
    assert abs_residual_quantile(r, 0.5) == 6.0


def test_ridge_and_naive_on_synthetic():
    df, clients = make_synthetic_panel(n_clients=3, n_hours=24 * 900, seed=1)
    y = df[clients[0]].to_numpy()
    t = np.arange(len(y))
    masks = chronological_masks(df.index)
    model = fit_ridge(y[masks["fit"]], t[masks["fit"]])
    yhat = predict_ridge(model, y, t)
    assert np.isfinite(yhat[masks["test"]]).mean() > 0.9
    mae = np.nanmean(np.abs(y[masks["test"]] - yhat[masks["test"]]))
    mae_naive = np.nanmean(np.abs(y[masks["test"]] - naive_24(y)[masks["test"]]))
    assert mae < 0.5  # synthetic scale ~1
    assert np.isfinite(mae_naive)


def test_recalibration_rules_cover_near_nominal():
    df, clients = make_synthetic_panel(n_clients=1, n_hours=24 * 900, seed=2)
    y = df[clients[0]].to_numpy()
    t = np.arange(len(y))
    masks = chronological_masks(df.index)
    model = fit_ridge(y[masks["fit"]], t[masks["fit"]])
    yhat = predict_ridge(model, y, t)
    train_resid = y[masks["fit"]] - yhat[masks["fit"]]
    fixed = fixed_conformal(y, yhat, t, masks["cal"], masks["test"])
    rolled = rolling_conformal(y, yhat, t, masks["test"])
    ada = adaptive_conformal(
        y, yhat, t, int(np.where(masks["test"])[0][0]), gamma=0.05,
        train_resid=train_resid, t_train=t[masks["fit"]],
        cal_resid=y[masks["cal"]] - yhat[masks["cal"]], cal_t=t[masks["cal"]],
        hour_scale=True,
    )
    for r in (fixed, rolled, ada):
        s = summarise(y[masks["test"]], r.lo[masks["test"]], r.hi[masks["test"]], float(np.mean(y)))
        assert s["n"] > 100
        assert 0.7 <= s["coverage"] <= 1.0
        assert s["mean_width_rel"] > 0


def test_interval_score_penalises_misses():
    y = np.array([0.0, 0.0, 0.0])
    lo = np.array([-1.0, -1.0, -1.0])
    hi = np.array([1.0, 1.0, 1.0])
    assert interval_score(y, lo, hi).mean() == 2.0
    miss = interval_score(np.array([3.0]), np.array([-1.0]), np.array([1.0]), alpha=0.1)
    assert miss[0] > 2.0


def test_cover_helper():
    assert cover(np.array([0.5]), np.array([0.0]), np.array([1.0]))[0]
