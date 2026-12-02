"""Every number and table quoted in the manuscript, computed from results/.

``python -m pgsub.numbers`` writes results/numbers.json.  The manuscript is a
template whose ``{{placeholders}}`` are filled from that file by
paper/build.py, so the text cannot drift from the results.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .data import ROOT, STRATA, load_frame, read_scores, read_summary
from .experiments import Study

RESULTS = ROOT / "results"
NICE = {"Activity": "Activity", "Binding": "Binding", "Expression": "Expression",
        "OrganismalFitness": "Organismal fitness", "Stability": "Stability"}


def rms(s) -> float:
    return float(np.sqrt(np.mean(np.asarray(s, float) ** 2)))


def f3(x) -> str:
    return f"{x:.3f}"


def f4(x) -> str:
    return f"{x:.4f}"


def pct(x, d: int = 0) -> str:
    return f"{100 * x:.{d}f}%"


def signed(x, d: int = 3) -> str:
    if round(abs(x), d) == 0:
        return f"{0:.{d}f}"
    return f"{x:+.{d}f}".replace("-", "−")


def md_table(header: list[str], rows: list[list], align: str | None = None,
             widths: list[int] | None = None) -> str:
    """Pipe table.  ``widths`` sets the number of dashes per column, which
    pandoc uses as relative column widths when the table is wider than a line."""
    align = align or "l" + "r" * (len(header) - 1)
    widths = widths or [4] * len(header)
    seps = []
    for a, wd in zip(align, widths):
        dashes = "-" * max(3, wd)
        seps.append({"l": ":" + dashes, "r": dashes + ":", "c": ":" + dashes + ":"}[a])
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(seps) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def build() -> dict:
    N: dict[str, str] = {}
    S = Study("Spearman")
    F = S.F

    # ------------------------------------------------------------ data
    raw = read_scores("Spearman")
    summ = read_summary("Spearman")
    N["n_assays"] = str(len(F.assays))
    N["n_units"] = str(len(F.units))
    N["n_proteins"] = str(F.assays["uniprot"].nunique())
    N["n_models_total"] = str(len(summ))
    N["n_models"] = str(len(S.models))
    incomplete = [c for c in summ["Model_name"] if raw[c].isna().any()]
    N["incomplete_model"] = ", ".join(incomplete)
    N["incomplete_missing"] = str(int(raw[incomplete[0]].isna().sum()))
    N["total_variants"] = f"{int(F.assays['n_variants'].sum()):,}"
    N["total_variants_m"] = f"{F.assays['n_variants'].sum() / 1e6:.2f}"
    N["n_families"] = str(len(np.unique(S.family)))
    fam_sizes = pd.Series(S.family).value_counts()
    N["n_multi_families"] = str(int((fam_sizes > 1).sum()))
    N["n_structure"] = str(int(S.structure.sum()))
    N["n_msa_only"] = str(int((S.group == "msa").sum()))
    N["n_sequence_only"] = str(int((S.group == "sequence").sum()))
    N["year_min"] = str(int(S.year.min()))
    N["year_max"] = str(int(S.year.max()))
    N["theta_min"] = f3(S.theta.min())
    N["theta_max"] = f3(S.theta.max())
    N["theta_sd"] = f3(np.std(S.theta, ddof=1))
    off = F.models["official_score"].to_numpy()
    N["n_reproduced"] = str(int(np.sum(np.abs(np.round(S.theta, 3) - off) < 1.5e-3)))
    N["n_models_minus1"] = str(len(S.models) - 1)
    top = summ.sort_values("Model_rank")["Average_Spearman"].to_numpy()
    N["theta_rank3"] = f3(top[2])
    N["theta_rank7"] = f3(top[6])
    N["gap_rank3_rank7"] = f3(top[2] - top[6])
    N["max_units_assays"] = str(int(F.units["n_assays"].max()))
    N["n_multi_assay_units"] = str(int((F.units["n_assays"] > 1).sum()))

    st = pd.read_csv(RESULTS / "structure.csv").set_index("stratum").reindex(STRATA)
    rows = [[NICE[s], int(r.units), int(r.assays), f"{int(r.variants):,}", pct(r.variant_share, 1),
             f4(r.unit_weight), pct(r.unit_share, 0)] for s, r in st.iterrows()]
    rows.append(["**All**", int(st.units.sum()), int(st.assays.sum()), f"{int(st.variants.sum()):,}", "100%", "", "100%"])
    N["table_structure"] = md_table(
        ["Function type", "Cells", "Assays", "Variants", "Share of variants", "Weight of one cell", "Share of cells"], rows,
        widths=[20, 7, 8, 11, 11, 11, 9])
    N["w_binding"] = f4(st.loc["Binding", "unit_weight"])
    N["w_stability"] = f4(st.loc["Stability", "unit_weight"])
    N["w_ratio"] = f"{st.loc['Binding', 'unit_weight'] / st.loc['Stability', 'unit_weight']:.1f}"
    N["kish"] = f"{1 / np.sum(S.w**2):.0f}"
    N["stab_cells_share"] = pct(st.loc["Stability", "unit_share"])
    N["stab_variant_share"] = pct(st.loc["Stability", "variant_share"], 1)
    N["bind_cells_share"] = pct(st.loc["Binding", "unit_share"])
    N["bind_variant_share"] = pct(st.loc["Binding", "variant_share"], 1)
    order = np.argsort(-S.cost)
    tot = S.cost.sum()
    for k in (1, 3, 5, 10):
        N[f"cost_top{k}"] = pct(S.cost[order[:k]].sum() / tot, 1)
    N["cost_median_unit"] = f"{int(np.median(S.cost)):,}"
    N["cost_top1_variants"] = f"{int(S.cost[order[0]]):,}"
    N["cost_top3_names"] = ", ".join(F.units.index[order[:3]].str.split("|").str[0])

    # --------------------------------------------------- leaderboard gaps
    P = pd.read_csv(RESULTS / "pairs.csv")
    N["adj_gap_median"] = f4(P.loc[P.adjacent, "delta"].abs().median())
    N["fam_gap_median"] = f3(P.loc[P.same_family, "delta"].abs().median())
    N["fam_gap_q1"] = f3(P.loc[P.same_family, "delta"].abs().quantile(0.25))
    N["fam_gap_q3"] = f3(P.loc[P.same_family, "delta"].abs().quantile(0.75))
    N["n_pairs"] = f"{len(P):,}"
    N["n_pairs_family"] = str(int(P.same_family.sum()))
    N["n_pairs_adjacent"] = str(int(P.adjacent.sum()))
    N["pair_sefull_all"] = f4(P["se_superpop_full"].median())
    N["pair_sefull_family"] = f4(P.loc[P.same_family, "se_superpop_full"].median())
    N["pair_adj_resolved_full"] = pct(np.mean(P.loc[P.adjacent, "delta"].abs() > 1.96 * P.loc[P.adjacent, "se_superpop_full"]), 0)

    T = pd.read_csv(RESULTS / "total_error.csv")
    se_full = T.groupby("model")["se_full"].first()
    N["se_full_median"] = f3(se_full.median())
    N["se_full_min"] = f3(se_full.min())
    N["se_full_max"] = f3(se_full.max())

    # ------------------------------------------------------ naive subsets
    NV = pd.read_csv(RESULTS / "naive.csv").set_index(["design", "n"])
    E = pd.read_csv(RESULTS / "efficiency.csv")
    err = E.groupby(["estimator", "n"])["rmse"].apply(rms).unstack(0)
    cov = E.groupby(["estimator", "n"])["coverage"].mean().unstack(0)
    covmin = E.groupby(["estimator", "n"])["coverage"].min().unstack(0)
    hw = E.groupby(["estimator", "n"])["half_width"].mean().unstack(0)
    rk = E.groupby(["estimator", "n"])["abs_rank_error"].mean().unstack(0)
    biasmax = E.groupby(["estimator", "n"])["bias"].apply(lambda s: s.abs().max()).unstack(0)
    ns = [10, 20, 40, 80]
    rows = []
    rows.append(["Random assays, plain average"] + [f3(NV.loc[("srs_plain", n), "rmse"]) for n in ns])
    rows.append(["Random assays, nested average"] + [f3(NV.loc[("srs_macro", n), "rmse"]) for n in ns])
    rows.append(["Stratified, proportional; weighted mean"] + [f3(NV.loc[("prop", n), "rmse"]) for n in ns])
    rows.append(["Stratified, equal; weighted mean"] + [f3(NV.loc[("equal", n), "rmse"]) for n in ns])
    rows.append(["Stratified, planned; difference estimator"] + [f3(err.loc[n, "diff"]) for n in ns])
    rows.append(["Stratified, planned; regression estimator"] + [f3(err.loc[n, "reg_types"]) for n in ns])
    N["table_naive"] = md_table(["Subset and estimator"] + [f"n = {n}" for n in ns], rows)
    for n in ns + [150]:
        N[f"naive_plain_{n}"] = f3(NV.loc[("srs_plain", n), "rmse"])
        N[f"naive_macro_{n}"] = f3(NV.loc[("srs_macro", n), "rmse"])
        N[f"naive_missing_{n}"] = pct(NV.loc[("srs_macro", n), "p_missing_function"], 0)
    N["naive_bias_mean"] = f3(NV.loc[("srs_plain", 40), "bias_mean"])
    N["naive_bias_max"] = f3(NV.loc[("srs_plain", 40), "bias_absmax"])
    # which model carries the largest bias of the plain average
    A = raw[list(S.models)].to_numpy()
    plain_bias = A.mean(0) - S.theta
    N["naive_bias_exact_mean"] = f3(plain_bias.mean())
    N["naive_bias_exact_max"] = f3(plain_bias.max())
    N["naive_bias_exact_min"] = signed(plain_bias.min())
    N["naive_bias_max_model"] = str(S.models[int(np.argmax(plain_bias))])
    N["naive_bias_n_positive"] = str(int((plain_bias > 0).sum()))
    N["naive_floor"] = f3(rms(plain_bias))
    N["equal_vs_prop_40"] = pct(1 - (NV.loc[("equal", 40), "rmse"] / NV.loc[("prop", 40), "rmse"]) ** 2, 0)
    N["equal_vs_prop_80"] = pct(1 - (NV.loc[("equal", 80), "rmse"] / NV.loc[("prop", 80), "rmse"]) ** 2, 0)

    # --------------------------------------------- design-based estimators
    for n in (10, 15, 20, 30, 40, 60, 80, 100, 120, 150):
        for est, key in (("mean", "mean"), ("diff", "diff"), ("reg_types", "reg"), ("reg_pc3", "pc3"), ("reg_cons", "regcons")):
            N[f"rmse_{key}_{n}"] = f3(err.loc[n, est])
            N[f"cov_{key}_{n}"] = pct(cov.loc[n, est], 1)
            N[f"covmin_{key}_{n}"] = pct(covmin.loc[n, est], 1)
            N[f"hw_{key}_{n}"] = f3(hw.loc[n, est])
            N[f"rank_{key}_{n}"] = f"{rk.loc[n, est]:.1f}"
    rows = []
    for n in (20, 40, 80, 120):
        for est, label in (("mean", "Weighted mean"), ("diff", "Difference"), ("reg_types", "Regression")):
            rows.append([n, label, f3(err.loc[n, est]), f"±{hw.loc[n, est]:.3f}", pct(cov.loc[n, est], 1),
                         pct(covmin.loc[n, est], 1), f"{rk.loc[n, est]:.1f}"])
    N["table_estimators"] = md_table(
        ["Cells", "Estimator", "RMSE", "Mean 95% half-width", "Coverage", "Lowest coverage, one model",
         "Mean rank error"], rows, "rlrrrrr", widths=[6, 15, 8, 12, 10, 14, 10])
    N["var_red_diff_40"] = pct(1 - (err.loc[40, "diff"] / err.loc[40, "mean"]) ** 2, 0)
    N["var_red_diff_range"] = "{} to {}".format(
        pct(min(1 - (err.loc[n, "diff"] / err.loc[n, "mean"]) ** 2 for n in (20, 40, 80, 120)), 0),
        pct(max(1 - (err.loc[n, "diff"] / err.loc[n, "mean"]) ** 2 for n in (20, 40, 80, 120)), 0))
    N["var_red_reg_vs_diff_40"] = pct(1 - (err.loc[40, "reg_types"] / err.loc[40, "diff"]) ** 2, 0)
    N["var_red_reg_vs_diff_80"] = pct(1 - (err.loc[80, "reg_types"] / err.loc[80, "diff"]) ** 2, 0)
    N["naive_over_diff_var_40"] = f"{(NV.loc[('srs_plain', 40), 'rmse'] / err.loc[40, 'diff']) ** 2:.1f}"
    unb = E[E.estimator.isin(["mean", "diff"])]
    z = unb["bias"] / (unb["rmse"] / np.sqrt(4000))
    N["bias_cases"] = f"{len(z):,}"
    N["bias_max_abs"] = f4(unb["bias"].abs().max())
    N["bias_max_z"] = f"{z.abs().max():.1f}"
    N["bias_share_z196"] = pct((z.abs() > 1.96).mean(), 1)
    N["max_bias_diff"] = f4(biasmax["diff"].max())
    N["max_bias_mean"] = f4(biasmax["mean"].max())
    N["max_bias_reg_40plus"] = f4(biasmax.loc[biasmax.index >= 40, "reg_types"].max())
    N["cov_mean_lo"] = pct(cov["mean"].min(), 1)
    N["cov_mean_hi"] = pct(cov["mean"].max(), 1)
    N["cov_diff_lo"] = pct(cov["diff"].min(), 1)
    N["cov_diff_hi"] = pct(cov["diff"].max(), 1)
    N["mc_draws"] = "4,000"

    def first_n(est: str, half_width: float):
        s = err[est]
        ok = s.index[1.96 * s <= half_width]
        return str(int(ok.min())) if len(ok) else "more than 150"
    rows = []
    for hwid in (0.05, 0.03, 0.02, 0.01):
        rows.append([f"±{hwid:.2f}", first_n("mean", hwid), first_n("diff", hwid), first_n("reg_types", hwid)])
        for est, key in (("mean", "mean"), ("diff", "diff"), ("reg_types", "reg")):
            N[f"need_{key}_{int(round(hwid * 100)):02d}"] = first_n(est, hwid)
    N["table_budget"] = md_table(["Target 95% half-width", "Weighted mean", "Difference", "Regression"], rows, "lrrr")

    T["infl_diff"] = np.sqrt(T.se_full**2 + T.se_diff**2) / T.se_full
    T["infl_mean"] = np.sqrt(T.se_full**2 + T.se_mean**2) / T.se_full
    med = T.groupby("n")[["infl_mean", "infl_diff", "se_diff", "se_mean"]].median()
    for n in (20, 40, 80, 120):
        N[f"infl_diff_{n}"] = pct(med.loc[n, "infl_diff"] - 1, 0)
        N[f"infl_mean_{n}"] = pct(med.loc[n, "infl_mean"] - 1, 0)
    N["infl_diff_n10pct"] = str(int(med.index[med["infl_diff"] <= 1.10].min()))
    N["infl_diff_n25pct"] = str(int(med.index[med["infl_diff"] <= 1.25].min()))
    N["infl_mean_n10pct"] = str(int(med.index[med["infl_mean"] <= 1.10].min()))

    ET = pd.read_csv(RESULTS / "efficiency_temporal.csv")
    terr = ET.groupby(["estimator", "n"])["rmse"].apply(rms).unstack(0)
    tcov = ET.groupby(["estimator", "n"])["coverage"].mean().unstack(0)
    N["n_temporal_targets"] = str(ET["model"].nunique())
    rows = []
    for n in (20, 40, 80):
        rows.append([n] + [f3(terr.loc[n, e]) for e in ("mean", "diff", "reg_types")]
                    + [pct(tcov.loc[n, e], 1) for e in ("mean", "diff", "reg_types")])
        for e, key in (("mean", "mean"), ("diff", "diff"), ("reg_types", "reg")):
            N[f"t_rmse_{key}_{n}"] = f3(terr.loc[n, e])
            N[f"t_cov_{key}_{n}"] = pct(tcov.loc[n, e], 1)
    N["table_temporal"] = md_table(
        ["Cells", "RMSE: mean", "RMSE: difference", "RMSE: regression", "Coverage: mean",
         "Coverage: difference", "Coverage: regression"], rows, "rrrrrrr", widths=[6, 9, 10, 10, 10, 10, 10])
    rows = []
    for n in (20, 40, 80, 120):
        rows.append([n] + [f3(err.loc[n, e]) for e in ("diff", "reg_cons", "reg_types", "reg_pc3")]
                    + [pct(cov.loc[n, e], 1) for e in ("diff", "reg_cons", "reg_types", "reg_pc3")])
    N["table_aux"] = md_table(
        ["Cells", "RMSE: difference", "RMSE: regression, consensus", "RMSE: regression, class-wise",
         "RMSE: regression, components", "Coverage: difference", "Coverage: consensus",
         "Coverage: class-wise", "Coverage: components"], rows, "rrrrrrrrr", widths=[6, 10, 10, 10, 11, 10, 10, 10, 11])
    AL = pd.read_csv(RESULTS / "allocation.csv")
    rows = [[int(r.n), r.allocation, f3(r.rmse), r.example_n_h] for r in AL.itertuples()]
    N["table_alloc"] = md_table(["Cells", "Allocation", "RMSE of the weighted mean",
                                 "Cells per function type"], rows, "rlrl")

    # ------------------------------------------------- fixed vs random
    X = pd.read_csv(RESULTS / "fixed_vs_random.csv")
    names = {"family": "Unseen family", "temporal": "Earlier years only", "type": "New model class"}
    g = X.groupby(["regime", "n"])
    fx = pd.DataFrame({
        "k": g["model"].size(), "refs_min": g["n_refs"].min(), "refs_max": g["n_refs"].max(),
        "w": g["err_weighted"].apply(rms), "f": g["err_factor"].apply(rms), "p": g["err_proxy"].apply(rms),
        "bw": g["err_weighted"].mean(), "bf": g["err_factor"].mean(), "bp": g["err_proxy"].mean(),
        "mw": g["err_weighted"].apply(lambda s: s.abs().max()), "mf": g["err_factor"].apply(lambda s: s.abs().max()),
        "mp": g["err_proxy"].apply(lambda s: s.abs().max()),
        "mean": g["rmse_mean"].apply(rms), "diff": g["rmse_diff"].apply(rms), "reg": g["rmse_reg"].apply(rms),
        "in_w": g["inside_weighted"].mean(), "in_f": g["inside_factor"].mean(), "in_p": g["inside_proxy"].mean(),
        "ing_f": g["insideg_factor"].mean(), "ing_p": g["insideg_proxy"].mean(),
        "cal_p": g["cal_proxy"].mean(), "calg_p": g["calg_proxy"].mean(),
        "cov_d": g["cover_diff"].mean(), "cov_r": g["cover_reg"].mean(),
    })
    rows, rows_c = [], []
    for regime in ("family", "temporal", "type"):
        for n in (20, 40, 80):
            r = fx.loc[(regime, n)]
            rows.append([names[regime], int(r.k), n, f3(r.w), f3(r.f), f3(r.p), f3(r["diff"]), f3(r.reg),
                         signed(r.bw), signed(r.bf), signed(r.bp)])
            rows_c.append([names[regime], n, pct(r.in_w, 0), pct(r.ing_f, 0), pct(r.ing_p, 0), pct(r.cov_d, 1), pct(r.cov_r, 1)])
            for key in ("w", "f", "p", "diff", "reg", "mean"):
                N[f"fx_{regime}_{key}_{n}"] = f3(r[key])
            for key in ("bw", "bf", "bp"):
                N[f"fx_{regime}_{key}_{n}"] = signed(r[key])
            for key in ("mw", "mf", "mp"):
                N[f"fx_{regime}_{key}_{n}"] = f3(r[key])
            for key in ("in_w", "in_f", "in_p", "ing_f", "ing_p"):
                N[f"fx_{regime}_{key}_{n}"] = pct(r[key], 0)
            N[f"fx_{regime}_cov_d_{n}"] = pct(r.cov_d, 1)
            N[f"fx_{regime}_cov_r_{n}"] = pct(r.cov_r, 1)
            N[f"fx_{regime}_cal_p_{n}"] = f4(r.cal_p)
            N[f"fx_{regime}_calg_p_{n}"] = f4(r.calg_p)
    N["table_fixed"] = md_table(
        ["Reference set", "Models", "Cells", "Anchors", "Factor model", "Proxy",
         "Random: difference", "Random: regression", "Anchors, mean error", "Factor, mean error", "Proxy, mean error"],
        rows, "lrrrrrrrrrr", widths=[17, 7, 6, 8, 8, 8, 10, 10, 9, 9, 9])
    N["table_fixed_cover"] = md_table(
        ["Reference set", "Cells", "Anchors", "Factor model", "Proxy",
         "Random: difference", "Random: regression"], rows_c, "lrrrrrr", widths=[20, 7, 9, 10, 9, 11, 11])
    for regime in ("family", "temporal", "type"):
        N[f"n_targets_{regime}"] = str(int(fx.loc[(regime, 40), "k"]))
        N[f"refs_{regime}"] = (str(int(fx.loc[(regime, 40), "refs_min"])) if fx.loc[(regime, 40), "refs_min"] == fx.loc[(regime, 40), "refs_max"]
                               else f"{int(fx.loc[(regime, 40), 'refs_min'])} to {int(fx.loc[(regime, 40), 'refs_max'])}")
    best_fixed_40 = min(fx.loc[("family", 40), k] for k in ("w", "f", "p"))
    N["fixed_gain_family_40"] = pct(1 - best_fixed_40 / fx.loc[("family", 40), "reg"], 0)
    N["fx_family_fixed_lo_40"] = f3(best_fixed_40)
    N["fx_family_fixed_hi_40"] = f3(max(fx.loc[("family", 40), k] for k in ("w", "f", "p")))
    # same 79 target models under both reference sets
    tm = set(X.loc[X.regime == "temporal", "model"])
    both = X[X.model.isin(tm) & X.regime.isin(["family", "temporal"])]
    cmp_ = both.groupby(["regime", "n"]).agg(w=("err_weighted", rms), f=("err_factor", rms), p=("err_proxy", rms),
                                               diff=("rmse_diff", rms), reg=("rmse_reg", rms))
    for n in (20, 40, 80):
        for key in ("w", "f", "p", "diff", "reg"):
            N[f"degrade_{key}_{n}"] = signed(100 * (cmp_.loc[("temporal", n), key] / cmp_.loc[("family", n), key] - 1), 0) + "%"
            N[f"common_family_{key}_{n}"] = f3(cmp_.loc[("family", n), key])
    N["proxy_cal_ratio_40"] = f"{fx.loc[('family', 40), 'p'] / fx.loc[('family', 40), 'cal_p']:.1f}"
    ins = fx[["in_w", "ing_f", "ing_p"]]
    N["fixed_cover_min"] = pct(ins.loc[ins.index.get_level_values("n") >= 20].min().min(), 0)
    N["fixed_cover_proxy_lo"] = pct(fx.loc[fx.index.get_level_values("n") >= 20, "ing_p"].min(), 0)
    N["fixed_cover_proxy_hi"] = pct(fx.loc[fx.index.get_level_values("n") >= 20, "ing_p"].max(), 0)
    sub = fx.loc[fx.index.get_level_values("n") >= 20]
    N["rand_cover_diff_lo"] = pct(sub["cov_d"].min(), 1)
    N["rand_cover_diff_hi"] = pct(sub["cov_d"].max(), 1)
    N["rand_cover_reg_lo"] = pct(sub["cov_r"].min(), 1)
    N["rand_cover_reg_hi"] = pct(sub["cov_r"].max(), 1)

    C = pd.read_csv(RESULTS / "anchor_curve.csv")
    cg = C.groupby("n")
    cw, cf, cp = cg["err_weighted"].apply(rms), cg["err_factor"].apply(rms), cg["err_proxy"].apply(rms)
    bw, bf, bp = cg["err_weighted"].mean(), cg["err_factor"].mean(), cg["err_proxy"].mean()
    cd = cg["se_diff"].apply(rms)
    N["curve_n_sizes"] = str(len(cw))
    N["curve_w_bias_5"] = signed(bw.loc[5])
    N["curve_w_bias_10"] = signed(bw.loc[10])
    N["curve_w_bias_25"] = signed(bw.loc[25])
    N["curve_w_bias_40"] = signed(bw.loc[40])
    N["curve_w_absbias_10"] = f3(abs(bw.loc[10]))
    N["curve_w_absbias_25"] = f3(abs(bw.loc[25]))
    N["curve_w_absbias_40"] = f3(abs(bw.loc[40]))
    N["curve_f_absbias_10"] = f3(abs(bf.loc[10]))
    N["curve_f_absbias_40"] = f3(abs(bf.loc[40]))
    N["curve_f_bias_10"] = signed(bf.loc[10])
    N["curve_f_bias_40"] = signed(bf.loc[40])
    N["curve_w_neg_count"] = str(int((bw < 0).sum()))
    N["curve_w_rmse_20"] = f3(cw.loc[20])
    N["curve_w_rmse_25"] = f3(cw.loc[25])
    N["curve_w_rmse_55"] = f3(cw.loc[55])
    N["curve_w_rmse_65"] = f3(cw.loc[65])
    N["curve_w_rmse_95"] = f3(cw.loc[95])
    N["curve_w_rmse_100"] = f3(cw.loc[100])
    for name, s in (("w", cw), ("f", cf), ("p", cp)):
        up = int((np.diff(s.to_numpy()) > 0).sum())
        N[f"curve_{name}_increases"] = str(up)
        N[f"curve_{name}_beats_random"] = str(int((s < cd).sum()))
    N["curve_steps"] = str(len(cw) - 1)
    N["curve_diff_increases"] = str(int((np.diff(cd.to_numpy()) > 0).sum()))
    N["curve_w_cover_min"] = pct(cg["inside_weighted"].mean().min(), 0)
    N["curve_w_cover_max"] = pct(cg["inside_weighted"].mean().max(), 0)
    N["curve_p_cover_min"] = pct(cg["insideg_proxy"].mean().min(), 0)
    N["curve_p_cover_max"] = pct(cg["insideg_proxy"].mean().max(), 0)

    # ------------------------------------------------------------ pairs
    PS = pd.read_csv(RESULTS / "pairs_summary.csv").set_index(["group", "n"])
    rows = []
    for grp in ("all pairs", "same family", "adjacent on leaderboard"):
        for n in (20, 40, 80, 120):
            r = PS.loc[(grp, n)]
            rows.append([grp.capitalize(), int(r.pairs), n, f4(r.median_se), f3(r.median_mdd80),
                         pct(r.p_correct_order, 1), pct(r.share_resolved95, 0)])
            key = {"all pairs": "all", "same family": "fam", "adjacent on leaderboard": "adj"}[grp]
            N[f"pair_{key}_se_{n}"] = f4(r.median_se)
            N[f"pair_{key}_mdd_{n}"] = f3(r.median_mdd80)
            N[f"pair_{key}_pc_{n}"] = pct(r.p_correct_order, 0)
            N[f"pair_{key}_res_{n}"] = pct(r.share_resolved95, 0)
            N[f"pair_{key}_tau_{n}"] = f"{r.expected_kendall_tau:.2f}"
    N["table_pairs"] = md_table(
        ["Pairs of models", "Pairs", "Cells", "Median SE of the difference", "Median detectable difference",
         "Ordered correctly", "Separated at 95%"], rows, "lrrrrrr", widths=[24, 7, 7, 13, 13, 10, 10])
    CK = pd.read_csv(RESULTS / "pairs_check.csv")
    N["pair_check_mean"] = f4((CK.p_mc - CK.p_normal).abs().mean())
    N["pair_check_max"] = f3((CK.p_mc - CK.p_normal).abs().max())
    N["pair_check_n"] = str(CK["pair"].nunique())

    # ------------------------------------------------------------- cost
    CO = pd.read_csv(RESULTS / "cost.csv")
    cg = CO.groupby(["cutoff", "n"])
    co = pd.DataFrame({"cost": cg["expected_cost_share"].mean(), "cut": cg["cut_cost_share"].first(),
                       "rmse": cg["rmse"].apply(rms), "rmsbias": cg["bias"].apply(rms),
                       "maxbias": cg["bias"].apply(lambda s: s.abs().max()),
                       "cover": cg["coverage"].mean(), "mincover": cg["coverage"].min()})
    rows = []
    for cut in (0, 1, 3, 5, 10):
        for n in (40, 80):
            r = co.loc[(cut, n)]
            rows.append([cut, pct(r.cut, 1), n, pct(r.cost, 1), f3(r.rmse), f4(r.rmsbias), f4(r.maxbias),
                         pct(r.cover, 1), pct(r.mincover, 1)])
        for n in (20, 40, 80):
            r = co.loc[(cut, n)]
            N[f"cost_{cut}_{n}"] = pct(r.cost, 1)
            N[f"cost_rmse_{cut}_{n}"] = f3(r.rmse)
            N[f"cost_rmsbias_{cut}_{n}"] = f4(r.rmsbias)
            N[f"cost_maxbias_{cut}_{n}"] = f4(r.maxbias)
            N[f"cost_cover_{cut}_{n}"] = pct(r.cover, 1)
            N[f"cost_mincover_{cut}_{n}"] = pct(r.mincover, 1)
    N["table_cost"] = md_table(
        ["Cells left out", "Their share of all variants", "Cells sampled", "Expected share of variants scored",
         "RMSE", "RMS bias over models", "Largest bias, one model", "Coverage", "Lowest coverage, one model"],
        rows, "rrrrrrrrr", widths=[8, 10, 8, 11, 7, 9, 9, 9, 10])
    N["cost_saving_3_40"] = f"{co.loc[(0, 40), 'cost'] / co.loc[(3, 40), 'cost']:.1f}"
    N["unit_share_40"] = pct(40 / S.N, 0)

    # ---------------------------------------------------------- metrics
    M = pd.read_csv(RESULTS / "metrics.csv")
    rows = []
    for metric in ("Spearman", "AUC", "MCC", "NDCG", "Top_recall"):
        m40 = M[(M.metric == metric) & (M.n == 40)].iloc[0]
        rows.append([{"Top_recall": "Top-K recall"}.get(metric, metric), f"{int(m40.official_scores_reproduced)}/{int(m40.models)}",
                     f3(m40.sd_across_models), f4(m40.median_se_superpop_full), f4(m40.rmse_mean), f4(m40.rmse_diff),
                     pct(1 - m40.variance_ratio_diff_vs_mean, 0), f"{m40.rmse_diff / m40.sd_across_models:.2f}"])
        N[f"metric_ratio_{metric}"] = f"{m40.rmse_diff / m40.sd_across_models:.2f}"
        N[f"metric_varred_{metric}"] = pct(1 - m40.variance_ratio_diff_vs_mean, 0)
    N["table_metrics"] = md_table(
        ["Metric", "Official scores reproduced", "SD of scores across models", "Sampling error of the full benchmark",
         "RMSE at 40 cells: weighted mean", "RMSE at 40 cells: difference", "Variance removed by the consensus",
         "RMSE (difference) / SD across models"], rows, "lrrrrrrr", widths=[10, 10, 9, 10, 10, 10, 10, 10])
    vr = [1 - M[(M.metric == m) & (M.n == 40)].iloc[0].variance_ratio_diff_vs_mean
          for m in ("Spearman", "AUC", "MCC", "Top_recall")]
    N["metric_varred_lo"] = pct(min(vr), 0)
    N["metric_varred_hi"] = pct(max(vr), 0)

    # --------------------------------------------------- model metadata
    meta = F.models.copy()
    fam = meta.groupby("family").agg(members=("type", "size"), type=("type", "first"),
                                     first_year=("year", "min"), last_year=("year", "max")).sort_values(
        ["members", "first_year"], ascending=[False, True])
    rows = [[idx, int(r.members), r.type, int(r.first_year) if r.first_year == r.last_year else f"{int(r.first_year)}–{int(r.last_year)}"]
            for idx, r in fam.iterrows()]
    N["table_families"] = md_table(["Family", "Models", "Type on the leaderboard", "Year"], rows, "lrll")
    yc = pd.Series(S.year).value_counts().sort_index()
    N["year_counts"] = ", ".join(f"{int(y)}: {int(c)}" for y, c in yc.items())
    return N


def main() -> None:
    N = build()
    (RESULTS / "numbers.json").write_text(json.dumps(N, indent=1, ensure_ascii=False))
    print(f"{len(N)} values written to results/numbers.json")


if __name__ == "__main__":
    main()
