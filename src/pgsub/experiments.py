"""All experiments of the paper.

Every function is deterministic given its seed and returns a tidy DataFrame.
Run everything with ``python -m pgsub.experiments`` (about ten minutes on two
cores); results are written to ``results/``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import anchors as anc
from .data import METRICS, ROOT, STRATA, load_frame, read_scores
from .designs import allocate, draw_many
from .estimators import (Population, auxiliaries, estimate, exact_variance,
                         optimal_beta, simulate, stratum_variances)

RESULTS = ROOT / "results"
GROUPS = ("sequence", "msa", "structure")
REGIMES = ("family", "temporal", "type")


class Study:
    """The sampling frame of one metric plus helpers shared by experiments."""

    def __init__(self, metric: str = "Spearman"):
        self.metric = metric
        self.F = load_frame(metric)
        self.pop = Population.from_strata(self.F.strata)
        self.Y = self.F.Y.to_numpy()
        self.models = np.array(self.F.Y.columns)
        m = self.F.models
        self.family = m["family"].to_numpy()
        self.year = m["year"].to_numpy().astype(int)
        self.structure = m["structure_aware"].to_numpy().astype(bool)
        msa = m["uses_msa"].to_numpy().astype(bool)
        self.group = np.where(self.structure, "structure", np.where(msa, "msa", "sequence"))
        self.w = self.F.weights
        self.theta = self.w @ self.Y
        self.cost = self.F.units["cost_variants"].to_numpy(float)
        self.N = len(self.w)
        self._cache: dict = {}

    # ------------------------------------------------------------------ sets
    def refs(self, j: int, regime: str) -> np.ndarray:
        """Reference models available when model j is the new one.

        family    every model outside j's family (no near-duplicates)
        temporal  every model published in an earlier year
        type      every model that does not use structure (only meaningful
                  for structure-aware targets)
        """
        if regime == "family":
            return np.flatnonzero(self.family != self.family[j])
        if regime == "temporal":
            return np.flatnonzero(self.year < self.year[j])
        if regime == "type":
            return np.flatnonzero(~self.structure)
        raise ValueError(regime)

    def targets(self, regime: str) -> np.ndarray:
        if regime == "family":
            return np.arange(len(self.models))
        if regime == "temporal":
            return np.flatnonzero(self.year >= 2022)
        if regime == "type":
            return np.flatnonzero(self.structure)
        raise ValueError(regime)

    # ------------------------------------------------------- auxiliary info
    def aux(self, refs: np.ndarray, kind: str) -> np.ndarray:
        """Auxiliary variables for every unit, from reference models only.

        cons   the mean score of all reference models (one column)
        types  the mean score of the single-sequence, MSA-based and
               structure-aware reference models (up to three columns; a group
               needs at least two reference models to be used)
        pcK    consensus plus K principal components of the reference scores
        """
        Yref = self.Y[:, refs]
        if kind == "cons":
            return Yref.mean(1, keepdims=True)
        if kind == "types":
            cols = [Yref[:, self.group[refs] == g].mean(1, keepdims=True)
                    for g in GROUPS if (self.group[refs] == g).sum() >= 2]
            return np.hstack(cols)
        if kind.startswith("pc"):
            return auxiliaries(Yref, self.pop, int(kind[2:]))
        raise ValueError(kind)

    def residual_var(self, refs: np.ndarray) -> np.ndarray:
        """Per-stratum variance of what the consensus fails to explain, averaged
        over reference models (each compared with the consensus of the others).
        It plans the allocation for a model that has not been scored yet."""
        key = ("rv", refs.tobytes())
        if key not in self._cache:
            Yref = self.Y[:, refs]
            K = Yref.shape[1]
            tot = Yref.sum(1)
            S2 = np.zeros(len(self.pop.idx))
            for k in range(K):
                S2 += stratum_variances(Yref[:, k] - (tot - Yref[:, k]) / (K - 1), self.pop)
            self._cache[key] = S2 / K
        return self._cache[key]

    def allocation(self, n: int, refs: np.ndarray) -> np.ndarray:
        """Neyman allocation planned from the reference models' residuals."""
        return allocate(n, self.pop.N_h, "neyman", a_h=self.pop.W_h**2 * self.residual_var(refs))

    def rank_of(self, j: int, value) -> np.ndarray:
        """Leaderboard rank that a score of ``value`` would give model j."""
        others = np.sort(np.delete(self.theta, j))
        return len(others) - np.searchsorted(others, value, side="right") + 1


# =========================================================== 1. structure
def exp_structure(S: Study) -> pd.DataFrame:
    u = S.F.units
    g = u.groupby("stratum")
    t = pd.DataFrame({
        "units": g.size(),
        "assays": g["n_assays"].sum(),
        "variants": g["cost_variants"].sum(),
        "unit_weight": g["weight"].first(),
    }).reindex(STRATA)
    t["weight_share"] = t["units"] * t["unit_weight"]
    t["variant_share"] = t["variants"] / t["variants"].sum()
    t["unit_share"] = t["units"] / t["units"].sum()
    return t.reset_index()


# ====================================================== 2. naive subsets
def exp_naive(S: Study, ns=(10, 20, 40, 80), R: int = 2000, seed: int = 11) -> pd.DataFrame:
    """Subsets drawn the way they usually are, scored the way they usually are.

    srs_plain    n assays at random, plain average of the assay scores
    srs_macro    n assays at random, ProteinGym's nested average over whatever
                 proteins and function types happen to be present
    prop         stratified by function type, proportional allocation
    equal        stratified by function type, equal allocation
    """
    rng = np.random.default_rng(seed)
    a = S.F.assays
    A = read_scores(S.metric)[list(S.models)].to_numpy()
    unit_code = pd.Categorical(a["unit"], categories=S.F.units.index).codes
    unit_stratum = S.F.strata
    n_assay = len(a)
    rows = []
    for n in ns:
        err_plain = np.empty((R, len(S.models)))
        err_macro = np.empty((R, len(S.models)))
        missing = np.empty(R)
        for r in range(R):
            pick = rng.choice(n_assay, size=n, replace=False)
            err_plain[r] = A[pick].mean(0) - S.theta
            codes = unit_code[pick]
            uu, inv = np.unique(codes, return_inverse=True)
            sums = np.zeros((len(uu), A.shape[1]))
            np.add.at(sums, inv, A[pick])
            unit_means = sums / np.bincount(inv)[:, None]
            st = unit_stratum[uu]
            present = np.unique(st)
            macro = np.mean([unit_means[st == h].mean(0) for h in present], axis=0)
            err_macro[r] = macro - S.theta
            missing[r] = len(present) < len(STRATA)
        for name, err in (("srs_plain", err_plain), ("srs_macro", err_macro)):
            rows.append({"design": name, "n": n,
                         "bias_mean": err.mean(0).mean(), "bias_absmax": np.abs(err.mean(0)).max(),
                         "rmse": np.sqrt((err**2).mean()),
                         "p_abs_gt_0.02": (np.abs(err) > 0.02).mean(),
                         "p_missing_function": missing.mean() if name == "srs_macro" else np.nan})
        for name in ("proportional", "equal"):
            n_h = allocate(n, S.pop.N_h, name)
            var = np.array([exact_variance(S.Y[:, j], S.pop, n_h) for j in range(len(S.models))])
            se = np.sqrt(var)
            rows.append({"design": name[:4] if name == "proportional" else name, "n": n,
                         "bias_mean": 0.0, "bias_absmax": 0.0, "rmse": np.sqrt(var.mean()),
                         "p_abs_gt_0.02": np.mean(2 * stats.norm.sf(0.02 / se)),
                         "p_missing_function": 0.0})
    return pd.DataFrame(rows)


# ============================================ 3. design-based estimators
def exp_efficiency(S: Study, ns=(10, 15, 20, 30, 40, 60, 80, 100, 120, 150), R: int = 4000,
                   seed: int = 23, regime: str = "family",
                   aux_kinds=("types", "pc3")) -> pd.DataFrame:
    """Error, bias, interval coverage and rank error of each estimator for
    every target model, under one sampling design per budget."""
    rng = np.random.default_rng(seed)
    rows = []
    for j in S.targets(regime):
        refs = S.refs(j, regime)
        y = S.Y[:, j]
        r_true = S.rank_of(j, S.theta[j])
        cons = S.aux(refs, "cons")
        for n in ns:
            n_h = S.allocation(n, refs)
            base = {"regime": regime, "model": S.models[j], "n": n, "n_refs": len(refs)}
            sims = {"cons": simulate(y, cons, S.pop, n_h, rng, R=R, beta_fixed=np.ones(1))}
            for kind in aux_kinds:
                sims[kind] = simulate(y, S.aux(refs, kind), S.pop, n_h, rng, R=R)
            todo = [("mean", sims["cons"], "mean"), ("diff", sims["cons"], "diff"),
                    ("reg_cons", sims["cons"], "reg")]
            todo += [(f"reg_{k}", sims[k], "reg") for k in aux_kinds]
            for name, out, key in todo:
                if key not in out:
                    continue
                err = out[key] - S.theta[j]
                hw = out[key + "_hw"]
                exact = np.nan
                if name == "mean":
                    exact = np.sqrt(exact_variance(y, S.pop, n_h))
                elif name == "diff":
                    exact = np.sqrt(exact_variance(y - cons[:, 0], S.pop, n_h))
                rows.append({**base, "estimator": name, "bias": err.mean(),
                             "rmse": np.sqrt((err**2).mean()), "exact_se": exact,
                             "coverage": np.mean(np.abs(err) <= hw), "half_width": np.mean(hw),
                             "abs_rank_error": np.mean(np.abs(S.rank_of(j, out[key]) - r_true))})
    return pd.DataFrame(rows)


def exp_allocation(S: Study, ns=(20, 40, 80)) -> pd.DataFrame:
    """Exact standard error of the stratified mean under three allocations,
    and the allocations themselves."""
    rows = []
    for n in ns:
        for method in ("proportional", "equal", "neyman"):
            ses, alloc = [], None
            for j in range(len(S.models)):
                refs = S.refs(j, "family")
                if method == "neyman":
                    S2 = np.mean([stratum_variances(S.Y[:, k], S.pop) for k in refs], axis=0)
                    n_h = allocate(n, S.pop.N_h, "neyman", a_h=S.pop.W_h**2 * S2)
                else:
                    n_h = allocate(n, S.pop.N_h, method)
                alloc = n_h
                ses.append(exact_variance(S.Y[:, j], S.pop, n_h))
            rows.append({"n": n, "allocation": method, "rmse": np.sqrt(np.mean(ses)),
                         "example_n_h": " ".join(map(str, alloc))})
    return pd.DataFrame(rows)


# ================================== 4. fixed learned subsets vs random
def _fit_fixed(S: Study, Yref: np.ndarray, path: list, n: int, groups: np.ndarray) -> dict:
    """Fit the three fixed-subset methods for one subset size.

    ``cal_*`` is the error each method shows on the reference models
    themselves: in-sample for the weighted anchors, cross-validated over
    models for the factor model, leave-one-model-out for the proxy.  It is
    what a user could report as an error bar without running the full
    benchmark.  ``calg_*`` is the stricter version that holds out whole
    families of reference models together."""
    a_idx, mass = anc.kmeans_anchors(Yref, S.w, n)
    rank, cal_factor = anc.choose_rank(Yref, S.w, a_idx)
    proxy = anc.proxy_fit(Yref, S.w, path[:n], groups=groups)
    theta_ref = S.w @ Yref
    cal_weighted = float(np.sqrt(np.mean((mass @ Yref[a_idx] - theta_ref) ** 2)))
    return {"anchors": a_idx, "mass": mass, "rank": rank, "coef": proxy["coef"],
            "b0": proxy["intercept"], "subset": path[:n], "cal_weighted": cal_weighted,
            "cal_factor": cal_factor, "cal_proxy": proxy["loo_rmse"],
            "calg_factor": anc.factor_group_cv(Yref, S.w, a_idx, rank, groups),
            "calg_proxy": proxy["group_rmse"]}


def _fixed_errors(S: Study, y: np.ndarray, Yref: np.ndarray, fit: dict, theta: float) -> dict:
    out = {"err_weighted": anc.weighted_estimate(y, fit["anchors"], fit["mass"]) - theta,
           "err_factor": anc.factor_estimate(y, Yref, S.w, fit["anchors"], fit["rank"]) - theta,
           "err_proxy": anc.proxy_estimate(y, fit["subset"], fit["coef"], fit["b0"]) - theta}
    for m in ("weighted", "factor", "proxy"):
        out[f"cal_{m}"] = fit[f"cal_{m}"]
        out[f"inside_{m}"] = bool(abs(out[f"err_{m}"]) <= 1.96 * fit[f"cal_{m}"])
    for m in ("factor", "proxy"):
        out[f"calg_{m}"] = fit[f"calg_{m}"]
        out[f"insideg_{m}"] = bool(abs(out[f"err_{m}"]) <= 1.96 * fit[f"calg_{m}"])
    return out


def _fixed_models(S: Study, refs: np.ndarray, ns) -> dict:
    """Everything the fixed-subset baselines learn from one reference set."""
    key = ("fixed", refs.tobytes(), tuple(ns))
    if key not in S._cache:
        Yref = S.Y[:, refs]
        path = anc.greedy_proxy(Yref, S.w, max(ns))
        S._cache[key] = {n: _fit_fixed(S, Yref, path, n, S.family[refs]) for n in ns}
    return S._cache[key]


def exp_fixed_vs_random(S: Study, ns=(10, 20, 40, 80), R: int = 2000, seed: int = 37,
                        regimes=REGIMES) -> pd.DataFrame:
    """Signed error of three fixed-subset methods and root-mean-square error of
    the randomised estimators, for every target under every regime."""
    rng = np.random.default_rng(seed)
    rows = []
    for regime in regimes:
        for j in S.targets(regime):
            refs = S.refs(j, regime)
            Yref = S.Y[:, refs]
            y = S.Y[:, j]
            fm = _fixed_models(S, refs, tuple(ns))
            cons = S.aux(refs, "cons")
            types = S.aux(refs, "types")
            for n in ns:
                n_h = S.allocation(n, refs)
                sim_c = simulate(y, cons, S.pop, n_h, rng, R=R, beta_fixed=np.ones(1))
                sim_t = simulate(y, types, S.pop, n_h, rng, R=R)
                row = {"regime": regime, "model": S.models[j], "n": n, "n_refs": len(refs),
                       "structure": bool(S.structure[j]), "year": int(S.year[j]),
                       **_fixed_errors(S, y, Yref, fm[n], S.theta[j]),
                       "rmse_mean": np.sqrt(((sim_c["mean"] - S.theta[j]) ** 2).mean()),
                       "rmse_diff": np.sqrt(((sim_c["diff"] - S.theta[j]) ** 2).mean()),
                       "bias_diff": (sim_c["diff"] - S.theta[j]).mean()}
                if "reg" in sim_t:
                    e = sim_t["reg"] - S.theta[j]
                    row.update({"rmse_reg": np.sqrt((e**2).mean()), "bias_reg": e.mean(),
                                "cover_reg": np.mean(np.abs(e) <= sim_t["reg_hw"])})
                row["cover_diff"] = np.mean(np.abs(sim_c["diff"] - S.theta[j]) <= sim_c["diff_hw"])
                rows.append(row)
    return pd.DataFrame(rows)


def exp_anchor_curve(S: Study, ns=tuple(range(5, 101, 5)), regime: str = "type") -> pd.DataFrame:
    """Error of the fixed-subset methods on a fine grid of subset sizes, to
    show how it moves as the subset grows.  One reference set, so cheap."""
    rows = []
    targets = S.targets(regime)
    refs = S.refs(targets[0], regime)
    assert all(np.array_equal(refs, S.refs(j, regime)) for j in targets)
    Yref = S.Y[:, refs]
    path = anc.greedy_proxy(Yref, S.w, max(ns))
    cons = S.aux(refs, "cons")[:, 0]
    for n in ns:
        fit = _fit_fixed(S, Yref, path, n, S.family[refs])
        n_h = S.allocation(n, refs)
        for j in targets:
            y = S.Y[:, j]
            rows.append({"n": n, "model": S.models[j],
                         **_fixed_errors(S, y, Yref, fit, S.theta[j]),
                         "se_diff": np.sqrt(exact_variance(y - cons, S.pop, n_h))})
    return pd.DataFrame(rows)


# ============================================= 5. comparing two models
def exp_pairs(S: Study, ns=(10, 20, 40, 80, 120), R: int = 4000, seed: int = 41,
              n_check: int = 300) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Paired comparisons on a shared stratified sample (equal allocation).

    Returns (per-pair table, summary by group and n, Monte Carlo check of the
    normal approximation used for the probability of a correct ordering).
    """
    i, j = np.triu_indices(len(S.models), 1)
    D = S.Y[:, i] - S.Y[:, j]
    delta = S.w @ D
    same = S.family[i] == S.family[j]
    order = np.argsort(-S.theta)
    pos = np.empty(len(order), int)
    pos[order] = np.arange(len(order))
    adjacent = np.abs(pos[i] - pos[j]) == 1
    se_full = np.sqrt([sum(S.pop.W_h[h] ** 2 * np.var(D[ix, k], ddof=1) / len(ix)
                           for h, ix in enumerate(S.pop.idx)) for k in range(D.shape[1])])
    pairs = pd.DataFrame({"a": S.models[i], "b": S.models[j], "delta": delta,
                          "same_family": same, "adjacent": adjacent, "se_superpop_full": se_full})
    for n in ns:
        n_h = allocate(n, S.pop.N_h, "equal")
        pairs[f"se_{n}"] = np.sqrt([exact_variance(D[:, k], S.pop, n_h) for k in range(D.shape[1])])
    z80 = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    rows = []
    groups = {"all pairs": np.ones(len(pairs), bool), "same family": same, "adjacent on leaderboard": adjacent}
    for n in ns:
        se = pairs[f"se_{n}"].to_numpy()
        p_ok = stats.norm.cdf(np.abs(delta) / se)
        for name, mask in groups.items():
            rows.append({"group": name, "n": n, "pairs": int(mask.sum()),
                         "median_se": np.median(se[mask]),
                         "median_mdd80": np.median(z80 * se[mask]),
                         "p_correct_order": p_ok[mask].mean(),
                         "share_resolved95": np.mean(np.abs(delta[mask]) > 1.96 * se[mask]),
                         "expected_kendall_tau": np.mean(2 * p_ok[mask] - 1)})
    for name, mask in groups.items():
        rows.append({"group": name, "n": S.N, "pairs": int(mask.sum()),
                     "median_se": 0.0, "median_mdd80": 0.0, "p_correct_order": 1.0,
                     "share_resolved95": 1.0, "expected_kendall_tau": 1.0})
    summary = pd.DataFrame(rows)

    rng = np.random.default_rng(seed)
    pick = rng.choice(len(pairs), size=n_check, replace=False)
    chk = []
    for n in (20, 40):
        n_h = allocate(n, S.pop.N_h, "equal")
        samples = draw_many(rng, S.pop.idx, n_h, R)
        for k in pick:
            est = sum(S.pop.W_h[h] * D[samples[h], k].mean(1) for h in range(len(samples)))
            chk.append({"n": n, "pair": int(k), "delta": delta[k],
                        "p_mc": np.mean(np.sign(est) == np.sign(delta[k])),
                        "p_normal": stats.norm.cdf(abs(delta[k]) / pairs[f"se_{n}"].iloc[k])})
    return pairs, summary, pd.DataFrame(chk)


# ====================================================== 6. compute cost
def exp_cost(S: Study, ns=(20, 40, 80), cutoffs=(0, 1, 3, 5, 10), R: int = 4000,
             seed: int = 53) -> pd.DataFrame:
    """Cost in variants scored, with and without leaving out the most
    expensive units.  A left-out unit is never scored; its score is predicted
    from the consensus of reference models plus the stratum's mean residual,
    which is the same formula as the difference estimator.  The estimator is
    then no longer design-unbiased, so its realised bias is reported."""
    rng = np.random.default_rng(seed)
    total = S.cost.sum()
    order = np.argsort(-S.cost)
    rows = []
    for k in cutoffs:
        cut = order[:k]
        keep = np.setdiff1d(np.arange(S.N), cut)
        idx = [ix[np.isin(ix, keep)] for ix in S.pop.idx]
        popR = Population(idx=idx, W_h=S.pop.W_h)  # weights stay those of the full strata
        cbar = np.array([S.cost[ix].mean() for ix in idx])
        for n in ns:
            for j in range(len(S.models)):
                refs = S.refs(j, "family")
                y = S.Y[:, j]
                x = S.aux(refs, "cons")
                n_h = allocate(n, popR.N_h, "neyman", a_h=S.pop.W_h**2 * S.residual_var(refs))
                samples = draw_many(rng, idx, n_h, R)
                ys = [y[s] for s in samples]
                xs = [x[s] for s in samples]
                Xbar_full = np.stack([x[ix].mean(0) for ix in S.pop.idx])
                out = estimate(ys, xs, Xbar_full, popR.N_h, S.pop.W_h, beta_fixed=np.ones(1))
                err = out["diff"] - S.theta[j]
                # allowance for the units that were predicted rather than sampled
                extra = np.zeros(R)
                for h, ix_full in enumerate(S.pop.idx):
                    k_h = int(np.isin(ix_full, cut).sum())
                    if k_h:
                        e = ys[h] - xs[h][..., 0]
                        s2 = e.var(-1, ddof=1)
                        extra += (S.pop.W_h[h] / len(ix_full)) ** 2 * k_h * s2 * (1 + k_h / len(idx[h]))
                hw = stats.t.ppf(0.975, int(out["dfe"])) * np.sqrt(out["diff_var"] + extra)
                rows.append({"cutoff": k, "n": n, "model": S.models[j],
                             "expected_cost_share": float((n_h * cbar).sum() / total),
                             "cut_cost_share": float(S.cost[cut].sum() / total),
                             "bias": err.mean(), "rmse": np.sqrt((err**2).mean()),
                             "coverage": np.mean(np.abs(err) <= hw), "half_width": hw.mean()})
    return pd.DataFrame(rows)


# ==================================================== 7. other metrics
def exp_metrics(ns=(20, 40, 80)) -> pd.DataFrame:
    """Headline quantities recomputed for each of ProteinGym's five metrics."""
    rows = []
    for metric in METRICS:
        S = Study(metric)
        official = S.F.models["official_score"].to_numpy()
        match = int(np.sum(np.abs(np.round(S.theta, 3) - official) < 1.5e-3))
        spread = float(np.std(S.theta, ddof=1))
        gaps = np.abs(np.diff(np.sort(S.theta)))
        se_super = np.sqrt([sum(S.pop.W_h[h] ** 2 * np.var(S.Y[ix, j], ddof=1) / len(ix)
                                for h, ix in enumerate(S.pop.idx)) for j in range(len(S.models))])
        for n in ns:
            v_mean, v_diff = [], []
            for j in range(len(S.models)):
                refs = S.refs(j, "family")
                n_h = S.allocation(n, refs)
                y = S.Y[:, j]
                v_mean.append(exact_variance(y, S.pop, allocate(n, S.pop.N_h, "equal")))
                v_diff.append(exact_variance(y - S.aux(refs, "cons")[:, 0], S.pop, n_h))
            rows.append({"metric": metric, "n": n, "models": len(S.models),
                         "official_scores_reproduced": match, "sd_across_models": spread,
                         "median_adjacent_gap": float(np.median(gaps)),
                         "median_se_superpop_full": float(np.median(se_super)),
                         "rmse_mean": float(np.sqrt(np.mean(v_mean))),
                         "rmse_diff": float(np.sqrt(np.mean(v_diff))),
                         "variance_ratio_diff_vs_mean": float(np.mean(v_diff) / np.mean(v_mean))})
    return pd.DataFrame(rows)


# ================================== 8. subset error vs benchmark error
def exp_total_error(S: Study, ns=tuple(range(10, 200, 5))) -> pd.DataFrame:
    """Subsampling error next to the benchmark's own sampling error.

    If the benchmark's units are themselves viewed as a sample of the proteins
    one could have assayed, the full-benchmark score has a standard error
    SE_full = sqrt(sum_h W_h^2 S_h^2 / N_h).  A subset adds its subsampling
    variance on top.  The table gives both for every model and budget."""
    rows = []
    for j in range(len(S.models)):
        refs = S.refs(j, "family")
        y = S.Y[:, j]
        e = y - S.aux(refs, "cons")[:, 0]
        se_full = np.sqrt(sum(S.pop.W_h[h] ** 2 * np.var(y[ix], ddof=1) / len(ix)
                              for h, ix in enumerate(S.pop.idx)))
        for n in ns:
            rows.append({"model": S.models[j], "n": n, "se_full": se_full,
                         "se_mean": np.sqrt(exact_variance(y, S.pop, allocate(n, S.pop.N_h, "equal"))),
                         "se_diff": np.sqrt(exact_variance(e, S.pop, S.allocation(n, refs)))})
    return pd.DataFrame(rows)


# ===================================================================== run
EXPERIMENTS = ("structure", "naive", "allocation", "efficiency", "efficiency_temporal",
               "fixed", "curve", "pairs", "cost", "metrics", "total")


def run(which=EXPERIMENTS, quick: bool = False) -> None:
    RESULTS.mkdir(exist_ok=True)
    S = Study("Spearman")
    R = 300 if quick else None
    timings = {}

    def save(name: str, df: pd.DataFrame) -> None:
        df.to_csv(RESULTS / f"{name}.csv", index=False)

    for name in which:
        t0 = time.time()
        if name == "structure":
            save("structure", exp_structure(S))
        elif name == "naive":
            save("naive", exp_naive(S, ns=(10, 15, 20, 30, 40, 60, 80, 100, 120, 150), R=R or 2000))
        elif name == "allocation":
            save("allocation", exp_allocation(S))
        elif name == "efficiency":
            save("efficiency", exp_efficiency(S, R=R or 4000))
        elif name == "efficiency_temporal":
            save("efficiency_temporal", exp_efficiency(S, ns=(20, 40, 80), R=R or 4000,
                                                       regime="temporal", seed=29))
        elif name == "fixed":
            save("fixed_vs_random", exp_fixed_vs_random(S, R=R or 2000))
        elif name == "curve":
            save("anchor_curve", exp_anchor_curve(S))
        elif name == "pairs":
            pairs, summary, chk = exp_pairs(S, R=R or 4000)
            save("pairs", pairs)
            save("pairs_summary", summary)
            save("pairs_check", chk)
        elif name == "cost":
            save("cost", exp_cost(S, R=R or 4000))
        elif name == "metrics":
            save("metrics", exp_metrics())
        elif name == "total":
            save("total_error", exp_total_error(S))
        else:
            raise ValueError(name)
        timings[name] = round(time.time() - t0, 1)
        print(f"{name:>20s}  {timings[name]:7.1f} s", flush=True)
    (RESULTS / "timings.json").write_text(json.dumps(timings, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiments", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--quick", action="store_true", help="few Monte Carlo draws, for a smoke test")
    args = ap.parse_args()
    run(args.experiments, quick=args.quick)


if __name__ == "__main__":
    main()
