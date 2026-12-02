"""Command line tool.

    python -m pgsub check
        Recompute every official ProteinGym score from the pinned tables.

    python -m pgsub panel --n 40 --seed 1 --out panels/n40_seed1.csv
        Draw a stratified random panel of benchmark cells and list its assays.
        Add --leave-out 3 to keep the three most expensive cells out of the
        sampling frame; the estimator then predicts them instead.

    python -m pgsub estimate --panel panels/n40_seed1.csv --scores my_scores.csv
        Estimate the full-benchmark score of a new model from its scores on a
        panel, with a 95% confidence interval.  ``my_scores.csv`` needs two
        columns: DMS_id and score (the per-assay metric of the new model).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from .data import METRICS, STRATA, load_frame
from .designs import allocate, draw
from .estimators import Population, estimate, stratum_variances

GROUPS = ("sequence", "msa", "structure")


def _reference(F):
    """Auxiliary variables from all published models: the consensus score and
    the three type-wise consensus scores, for every unit."""
    Y = F.Y.to_numpy()
    m = F.models
    structure = m["structure_aware"].to_numpy().astype(bool)
    msa = m["uses_msa"].to_numpy().astype(bool)
    group = np.where(structure, "structure", np.where(msa, "msa", "sequence"))
    cons = Y.mean(1, keepdims=True)
    types = np.hstack([Y[:, group == g].mean(1, keepdims=True) for g in GROUPS])
    return Y, cons, types


def planned_allocation(F, n: int, N_h=None) -> np.ndarray:
    """Neyman allocation from the residuals of published models around the
    consensus of the other published models.  ``N_h`` caps the allocation
    when some cells are kept out of the sampling frame."""
    Y = F.Y.to_numpy()
    pop = Population.from_strata(F.strata)
    K = Y.shape[1]
    tot = Y.sum(1)
    S2 = np.mean([stratum_variances(Y[:, k] - (tot - Y[:, k]) / (K - 1), pop) for k in range(K)], axis=0)
    return allocate(n, pop.N_h if N_h is None else N_h, "neyman", a_h=pop.W_h**2 * S2)


def costliest_cells(F, k: int) -> np.ndarray:
    """Positions of the k cells with the most variants."""
    return np.argsort(-F.units["cost_variants"].to_numpy(), kind="stable")[:k]


def make_panel(n: int, seed: int, metric: str = "Spearman", leave_out: int = 0) -> pd.DataFrame:
    """Stratified random panel of n cells.  With ``leave_out`` = k the k
    costliest cells are removed from the sampling frame first."""
    F = load_frame(metric)
    pop = Population.from_strata(F.strata)
    cut = costliest_cells(F, leave_out)
    idx = [ix[~np.isin(ix, cut)] for ix in pop.idx]
    n_h = planned_allocation(F, n, N_h=np.array([len(ix) for ix in idx]))
    picked = draw(np.random.default_rng(seed), idx, n_h)
    units = F.units.index[picked]
    a = F.assays[F.assays["unit"].isin(units)].copy()
    a = a[["assay", "unit", "stratum", "uniprot", "n_variants", "seq_len"]].rename(columns={"assay": "DMS_id"})
    name = f"n{n}_seed{seed}" + (f"_cut{leave_out}" if leave_out else "")
    a.insert(0, "panel", name)
    a["excluded_cells"] = ";".join(F.units.index[cut])
    return a.sort_values(["stratum", "unit", "DMS_id"]).reset_index(drop=True)


def estimate_from_scores(panel: pd.DataFrame, scores: pd.DataFrame, metric: str = "Spearman",
                         level: float = 0.95) -> dict:
    """Estimates for a new model scored on every assay of a panel."""
    F = load_frame(metric)
    pop = Population.from_strata(F.strata)
    Y, cons, types = _reference(F)
    s = scores.set_index("DMS_id")["score"]
    missing = [d for d in panel["DMS_id"] if d not in s.index]
    if missing:
        raise ValueError(f"scores are missing for {len(missing)} panel assays, e.g. {missing[:3]}")
    per_unit = panel.assign(score=panel["DMS_id"].map(s)).groupby("unit")["score"].mean()
    pos = F.units.index.get_indexer(per_unit.index)
    if (pos < 0).any():
        raise ValueError("the panel contains units that are not in the benchmark")
    strata = F.strata[pos]
    present = [h for h in range(len(STRATA)) if (strata == h).any()]
    if len(present) < len(STRATA):
        raise ValueError("the panel must contain at least one unit of every function type")
    excluded = []
    if "excluded_cells" in panel.columns and isinstance(panel["excluded_cells"].iloc[0], str):
        excluded = [c for c in panel["excluded_cells"].iloc[0].split(";") if c]
    cut = F.units.index.get_indexer(excluded)
    if (cut < 0).any() or np.isin(pos, cut).any():
        raise ValueError("the panel's excluded cells are unknown or overlap the scored cells")
    M_h = np.array([len(ix) - int(np.isin(ix, cut).sum()) for ix in pop.idx])  # cells that could be drawn
    ys = [per_unit.to_numpy()[strata == h] for h in present]
    out = {"metric": metric, "units_scored": int(len(pos)), "assays_scored": int(len(panel)),
           "cells_left_out": len(excluded),
           "allocation": {STRATA[h]: int((strata == h).sum()) for h in present}}
    for label, X, fixed in (("difference", cons, np.ones(1)), ("regression", types, None)):
        xs = [X[pos][strata == h] for h in present]
        Xbar = np.stack([X[ix].mean(0) for ix in pop.idx])  # over all cells, drawn or not
        r = estimate(ys, xs, Xbar, M_h, pop.W_h, beta_fixed=fixed, level=level)
        if label == "difference":
            var = float(r["diff_var"])
            for h, ix in enumerate(pop.idx):  # allowance for cells predicted, not sampled
                k_h = len(ix) - M_h[h]
                if k_h and len(ys[h]) > 1:
                    s2 = np.var(ys[h] - xs[h][:, 0], ddof=1)
                    var += (pop.W_h[h] / len(ix)) ** 2 * k_h * s2 * (1 + k_h / M_h[h])
            tq = float(r["diff_hw"]) / np.sqrt(float(r["diff_var"])) if float(r["diff_var"]) > 0 else 0.0
            out["difference"] = {"estimate": float(r["diff"]), "half_width": float(tq * np.sqrt(var))}
            if not excluded:  # the plain mean has no way to account for cells never drawn
                out["stratified_mean"] = {"estimate": float(r["mean"]), "half_width": float(r["mean_hw"])}
        elif "reg" in r and not excluded:  # leaving cells out was validated for the difference estimator only
            out["regression"] = {"estimate": float(r["reg"]), "half_width": float(r["reg_hw"])}
    theta = F.theta().to_numpy()
    d = out["difference"]
    lo, hi = d["estimate"] - d["half_width"], d["estimate"] + d["half_width"]
    out["rank_range_difference"] = [int((theta > hi).sum() + 1), int((theta > lo).sum() + 1)]
    out["published_models_compared"] = int(len(theta))
    return out


def check() -> int:
    bad = 0
    for metric in METRICS:
        F = load_frame(metric, drop_incomplete=False)
        mine = F.theta().round(3)
        off = F.models["official_score"]
        ok = (mine - off).abs() < 1.5e-3
        complete = F.Y.notna().all()
        print(f"{metric:>10s}: {int(ok.sum())} of {len(ok)} official scores reproduced "
              f"({int((~complete).sum())} model(s) lack some assays)")
        bad += int((~ok & complete).sum())
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pgsub", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("panel")
    p.add_argument("--n", type=int, required=True, help="number of units (protein x function cells)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--leave-out", type=int, default=0,
                   help="keep the k most expensive cells out of the sampling frame (0 to 5 is sensible)")
    e = sub.add_parser("estimate")
    e.add_argument("--panel", required=True)
    e.add_argument("--scores", required=True)
    e.add_argument("--metric", default="Spearman", choices=METRICS)
    args = ap.parse_args(argv)

    if args.cmd == "check":
        return 1 if check() else 0
    if args.cmd == "panel":
        panel = make_panel(args.n, args.seed, leave_out=args.leave_out)
        panel.to_csv(args.out, index=False)
        share = panel["n_variants"].sum() / load_frame().assays["n_variants"].sum()
        print(f"{panel['unit'].nunique()} units, {len(panel)} assays, "
              f"{panel['n_variants'].sum():,} variants ({share:.1%} of the benchmark) -> {args.out}")
        return 0
    if args.cmd == "estimate":
        res = estimate_from_scores(pd.read_csv(args.panel), pd.read_csv(args.scores), args.metric)
        print(f"cells scored: {res['units_scored']}  assays scored: {res['assays_scored']}  "
              f"cells left out and predicted: {res['cells_left_out']}")
        for key in ("stratified_mean", "difference", "regression"):
            if key in res:
                r = res[key]
                print(f"{key:>16s}: {r['estimate']:.4f}  95% CI [{r['estimate'] - r['half_width']:.4f}, "
                      f"{r['estimate'] + r['half_width']:.4f}]")
        lo, hi = res["rank_range_difference"]
        print(f"rank among {res['published_models_compared']} published models, from the difference "
              f"estimator's interval: {lo} to {hi}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
