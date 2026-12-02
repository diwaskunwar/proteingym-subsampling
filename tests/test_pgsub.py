"""Tests.  Run with:  PYTHONPATH=src python -m pytest -q"""
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest

from pgsub import anchors as anc
from pgsub.cli import estimate_from_scores, make_panel
from pgsub.data import METRICS, STRATA, load_frame, read_scores
from pgsub.designs import allocate, allocate_cost, draw, draw_many
from pgsub.estimators import (Population, estimate, exact_variance, optimal_beta,
                              simulate)


# ------------------------------------------------------------------ data
@pytest.mark.parametrize("metric", METRICS)
def test_official_scores_are_reproduced(metric):
    F = load_frame(metric)
    mine = F.theta().round(3)
    assert len(mine) == 96  # 97 models, one lacks 17 assays
    assert (mine - F.models["official_score"]).abs().max() < 1.5e-3


def test_frame_structure():
    F = load_frame()
    assert len(F.assays) == 217 and len(F.units) == 200
    assert np.isclose(F.weights.sum(), 1.0)
    by = F.units.groupby("stratum")["weight"].sum()
    assert np.allclose(by.to_numpy(), 0.2)
    assert F.units.groupby("stratum").size().reindex(STRATA).tolist() == [40, 12, 18, 64, 66]
    assert F.models[["type", "year", "family"]].notna().all().all()


def test_unit_scores_are_assay_means():
    F = load_frame()
    raw = read_scores()
    unit = F.assays.loc[F.assays["uniprot"] == "SPG1_STRSG", "unit"].iloc[0]
    rows = F.assays.index[F.assays["unit"] == unit]
    assert len(rows) == 2
    assert np.isclose(F.Y.loc[unit, "ESM-1b"], raw.loc[rows, "ESM-1b"].mean())


# --------------------------------------------------------------- designs
@pytest.mark.parametrize("method", ["proportional", "equal", "neyman"])
@pytest.mark.parametrize("n", [5, 10, 23, 40, 150, 200, 500])
def test_allocation_is_feasible(method, n):
    N_h = np.array([40, 12, 18, 64, 66])
    a = np.array([3.0, 9.0, 4.0, 1.0, 2.0])
    n_h = allocate(n, N_h, method, a_h=a)
    assert n_h.sum() == min(n, N_h.sum())
    assert (n_h <= N_h).all() and (n_h >= 1).all()
    if n >= 10:
        assert (n_h >= 2).all()


def test_neyman_is_optimal_by_brute_force():
    N_h = np.array([5, 4, 6])
    a = np.array([1.0, 7.0, 2.5])
    n = 9
    best = min((sum(a / np.array(c)), c) for c in product(range(2, 7), repeat=3)
               if sum(c) == n and all(np.array(c) <= N_h))
    n_h = allocate(n, N_h, "neyman", a_h=a)
    assert np.isclose(sum(a / n_h), best[0])


def test_cost_allocation_respects_budget():
    N_h = np.array([10, 10])
    n_h = allocate_cost(30.0, N_h, a_h=np.array([1.0, 1.0]), c_h=np.array([1.0, 10.0]))
    assert (n_h * np.array([1.0, 10.0])).sum() <= 30.0
    assert n_h[0] > n_h[1]


def test_draws_are_stratified():
    rng = np.random.default_rng(0)
    idx = [np.arange(0, 6), np.arange(6, 10)]
    s = draw(rng, idx, [3, 2])
    assert (s < 6).sum() == 3 and (s >= 6).sum() == 2 and len(set(s)) == 5
    many = draw_many(rng, idx, [3, 4], 50)
    assert many[0].shape == (50, 3) and many[1].shape == (50, 4)
    assert all(len(set(r)) == 3 for r in many[0])


# ------------------------------------------------------------ estimators
def _tiny():
    rng = np.random.default_rng(3)
    strata = np.array([0] * 4 + [1] * 5)
    y = rng.normal(size=9)
    x = y + rng.normal(scale=0.3, size=9)
    return Population.from_strata(strata, W_h=[0.3, 0.7]), y, x


def test_unbiasedness_and_variance_by_full_enumeration():
    """Enumerate every possible stratified sample of a tiny population."""
    pop, y, x = _tiny()
    n_h = [2, 3]
    theta = sum(W * y[ix].mean() for ix, W in zip(pop.idx, pop.W_h))
    est_mean, est_diff = [], []
    for s0 in combinations(pop.idx[0], 2):
        for s1 in combinations(pop.idx[1], 3):
            ys = [y[list(s0)], y[list(s1)]]
            xs = [x[list(s0)][:, None], x[list(s1)][:, None]]
            Xbar = np.array([[x[ix].mean()] for ix in pop.idx])
            r = estimate(ys, xs, Xbar, pop.N_h, pop.W_h, beta_fixed=np.array([0.8]))
            est_mean.append(float(r["mean"]))
            est_diff.append(float(r["diff"]))
    assert np.isclose(np.mean(est_mean), theta)
    assert np.isclose(np.mean(est_diff), theta)  # unbiased for any fixed coefficient
    assert np.isclose(np.var(est_mean), exact_variance(y, pop, n_h))
    assert np.isclose(np.var(est_diff), exact_variance(y - 0.8 * x, pop, n_h))


def test_variance_estimator_is_unbiased_by_enumeration():
    pop, y, _ = _tiny()
    n_h = [2, 3]
    v = [float(estimate([y[list(s0)], y[list(s1)]], None, None, pop.N_h, pop.W_h)["mean_var"])
         for s0 in combinations(pop.idx[0], 2) for s1 in combinations(pop.idx[1], 3)]
    assert np.isclose(np.mean(v), exact_variance(y, pop, n_h))


def test_difference_is_exact_when_auxiliary_explains_everything():
    rng = np.random.default_rng(1)
    strata = np.repeat([0, 1, 2], 20)
    pop = Population.from_strata(strata)
    x = rng.normal(size=60)
    y = x + np.array([0.1, -0.2, 0.3])[strata]
    out = simulate(y, x[:, None], pop, [4, 5, 6], rng, R=200, beta_fixed=np.ones(1))
    theta = np.mean([y[ix].mean() for ix in pop.idx])
    assert np.allclose(out["diff"], theta)
    assert np.allclose(out["diff_var"], 0.0, atol=1e-20)
    assert out["mean"].std() > 0.05


def test_regression_recovers_a_linear_relation():
    rng = np.random.default_rng(2)
    strata = np.repeat([0, 1], 30)
    pop = Population.from_strata(strata)
    X = rng.normal(size=(60, 2))
    y = X @ np.array([2.0, -1.0]) + np.array([0.5, -0.5])[strata]
    out = simulate(y, X, pop, [6, 6], rng, R=100)
    theta = np.mean([y[ix].mean() for ix in pop.idx])
    assert np.allclose(out["reg"], theta, atol=1e-6)
    assert np.allclose(out["reg_beta"], [2.0, -1.0], atol=1e-5)
    assert np.allclose(optimal_beta(y, X, pop, [6, 6]), [2.0, -1.0], atol=1e-6)


def test_interval_coverage_on_synthetic_population():
    rng = np.random.default_rng(5)
    strata = np.repeat([0, 1, 2, 3, 4], [40, 12, 18, 64, 66])
    pop = Population.from_strata(strata)
    x = rng.normal(size=200)
    y = 0.4 + 0.9 * x + rng.normal(scale=0.6, size=200)
    theta = np.mean([y[ix].mean() for ix in pop.idx])
    out = simulate(y, x[:, None], pop, allocate(40, pop.N_h, "equal"), rng, R=4000, beta_fixed=np.ones(1))
    for key in ("mean", "diff", "reg"):
        cover = np.mean(np.abs(out[key] - theta) <= out[key + "_hw"])
        assert 0.93 < cover < 0.97, (key, cover)
    assert out["diff"].std() < 0.75 * out["mean"].std()


def test_estimators_are_unbiased_on_the_real_benchmark():
    F = load_frame()
    pop = Population.from_strata(F.strata)
    Y = F.Y.to_numpy()
    j = list(F.Y.columns).index("ESM2 (650M)")
    refs = [k for k in range(Y.shape[1]) if k != j]
    x = Y[:, refs].mean(1, keepdims=True)
    theta = F.weights @ Y[:, j]
    rng = np.random.default_rng(7)
    out = simulate(Y[:, j], x, pop, allocate(40, pop.N_h, "equal"), rng, R=20000, beta_fixed=np.ones(1))
    for key in ("mean", "diff"):
        se = out[key].std() / np.sqrt(20000)
        assert abs(out[key].mean() - theta) < 4 * se
    assert np.isclose(out["mean"].var(), exact_variance(Y[:, j], pop, allocate(40, pop.N_h, "equal")), rtol=0.05)


# --------------------------------------------------------------- anchors
def test_anchor_weights_sum_to_one():
    F = load_frame()
    Y = F.Y.to_numpy()
    a, mass = anc.kmeans_anchors(Y[:, :50], F.weights, 20)
    assert len(set(a)) == 20 and np.isclose(mass.sum(), 1.0)


def test_greedy_proxy_scores_match_explicit_leave_one_out():
    """The rank-one-update shortcut must agree with refitting the ridge
    regression once per left-out model."""
    rng = np.random.default_rng(4)
    N, K, lam, c = 12, 9, 0.1, 10.0
    Yref = rng.normal(size=(N, K))
    w = np.full(N, 1.0 / N)
    t = w @ Yref

    def explicit(subset):
        Z = np.hstack([Yref[subset].T, np.full((K, 1), c)])  # models x (features + intercept)
        errs = []
        for i in range(K):
            keep = np.arange(K) != i
            coef = np.linalg.solve(Z[keep].T @ Z[keep] + lam * np.eye(Z.shape[1]), Z[keep].T @ t[keep])
            errs.append((t[i] - Z[i] @ coef) ** 2)
        return np.mean(errs)

    path = anc.greedy_proxy(Yref, w, 4, lam=lam, intercept_scale=c)
    chosen = []
    for step in range(4):
        cands = [u for u in range(N) if u not in chosen]
        scores = [explicit(chosen + [u]) for u in cands]
        assert cands[int(np.argmin(scores))] == path[step]
        chosen.append(path[step])


def test_proxy_is_exact_when_the_subset_is_everything():
    F = load_frame()
    Y = F.Y.to_numpy()[:30, :60]
    w = np.full(30, 1 / 30)
    fit = anc.proxy_fit(Y, w, np.arange(30), lams=(1e-8,), groups=np.arange(60) // 4)
    assert np.allclose(fit["coef"], w, atol=1e-3) and abs(fit["intercept"]) < 1e-3
    assert fit["loo_rmse"] < 1e-3 and fit["group_rmse"] < 1e-3


# ------------------------------------------------------------------- cli
def test_panel_and_estimate_roundtrip():
    panel = make_panel(40, seed=1)
    assert panel["unit"].nunique() == 40
    assert set(panel["stratum"]) == set(STRATA)
    F = load_frame()
    raw = read_scores().set_index("DMS ID")
    model = "TranceptEVE L"
    scores = pd.DataFrame({"DMS_id": panel["DMS_id"], "score": raw.loc[panel["DMS_id"], model].to_numpy()})
    res = estimate_from_scores(panel, scores)
    truth = F.theta()[model]
    for key in ("stratified_mean", "difference", "regression"):
        assert abs(res[key]["estimate"] - truth) < 3 * res[key]["half_width"]
    assert res["difference"]["half_width"] < res["stratified_mean"]["half_width"]
    lo, hi = res["rank_range_difference"]
    assert 1 <= lo <= hi <= 97


def test_estimate_rejects_incomplete_scores():
    panel = make_panel(20, seed=2)
    scores = pd.DataFrame({"DMS_id": panel["DMS_id"].iloc[:-1], "score": 0.3})
    with pytest.raises(ValueError):
        estimate_from_scores(panel, scores)


def test_panel_with_costliest_cells_left_out():
    F = load_frame()
    panel = make_panel(40, seed=3, leave_out=3)
    excluded = panel["excluded_cells"].iloc[0].split(";")
    assert len(excluded) == 3 and not set(excluded) & set(panel["unit"])
    assert excluded[0].startswith("SPG1_STRSG")
    full = make_panel(40, seed=3)
    assert panel["unit"].nunique() == 40 and full["excluded_cells"].iloc[0] == ""
    raw = read_scores().set_index("DMS ID")
    model = "ESM-1b"
    scores = pd.DataFrame({"DMS_id": panel["DMS_id"], "score": raw.loc[panel["DMS_id"], model].to_numpy()})
    res = estimate_from_scores(panel, scores)
    assert res["cells_left_out"] == 3 and "regression" not in res and "stratified_mean" not in res
    assert abs(res["difference"]["estimate"] - F.theta()[model]) < 3 * res["difference"]["half_width"]
