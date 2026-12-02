"""Figures of the paper, drawn from the CSV files in results/.

Colours come from a palette that was checked for colour-vision-deficiency
separation; every multi-series plot also carries a legend, marker shapes and
direct labels, and every plotted value is available in results/*.csv.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

from .data import ROOT, STRATA

RESULTS = ROOT / "results"
FIGS = ROOT / "paper" / "figures"

INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # randomised estimators
MAGENTA, GREEN, VIOLET = "#ee7fac", "#008a17", "#6a4ce2"  # fixed learned subsets
RAMP4 = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # ordered series, light to dark
NICE = {"Activity": "Activity", "Binding": "Binding", "Expression": "Expression",
        "OrganismalFitness": "Organismal fitness", "Stability": "Stability"}


def rms(s) -> float:
    return float(np.sqrt(np.mean(np.asarray(s, float) ** 2)))


def style() -> None:
    fam = "Inter" if any(f.name == "Inter" for f in matplotlib.font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": fam, "font.size": 8.5, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.labelsize": 8.5, "axes.titlesize": 9, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.minor.size": 0, "ytick.minor.size": 0,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "figure.dpi": 150,
    })


def line(ax, x, y, color, marker, label, **kw):
    """2-pt line with ringed markers (the white ring keeps crossings legible)."""
    kw.setdefault("markersize", 6.5)
    return ax.plot(x, y, color=color, marker=marker, markerfacecolor=color,
                   markeredgecolor="white", markeredgewidth=1.4, label=label, **kw)


def plain_ticks(ax, axis: str, ticks, fmt) -> None:
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())


def save(fig, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png")
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)


def hbar(ax, y, value, height, color):
    """Horizontal bar: square at the baseline, rounded at the data end."""
    fig = ax.figure
    fig.canvas.draw()
    box = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_per_px = (x1 - x0) / box.width
    y_per_px = abs(y1 - y0) / box.height
    r = 3.0 * x_per_px * fig.dpi / 72  # ~3 pt corner radius
    if value <= 2 * r:
        ax.add_patch(Rectangle((0, y - height / 2), value, height, color=color, lw=0))
        return
    ax.add_patch(Rectangle((0, y - height / 2), value - r, height, color=color, lw=0))
    ax.add_patch(FancyBboxPatch((r, y - height / 2), value - r, height,
                                boxstyle=f"round,pad=0,rounding_size={r}",
                                mutation_aspect=y_per_px / x_per_px, color=color, lw=0))


# ------------------------------------------------------------- figure 1
def fig_structure() -> None:
    t = pd.read_csv(RESULTS / "structure.csv").set_index("stratum").reindex(STRATA)
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    ax.set_xlim(0, 0.50)
    ax.set_ylim(len(t) - 0.45, -0.55)
    ax.grid(axis="y", visible=False)
    ax.axvline(0.20, color=INK2, lw=0.9, zorder=1)
    h = 0.30
    box = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}
    for i, (name, row) in enumerate(t.iterrows()):
        hbar(ax, i - 0.17, row["unit_share"], h, NEUTRAL)
        hbar(ax, i + 0.17, row["variant_share"], h, BLUE)
        ax.text(row["unit_share"] + 0.006, i - 0.17, f"{row['unit_share']:.0%}", va="center",
                fontsize=7.5, color=INK2, bbox=box, zorder=3)
        ax.text(row["variant_share"] + 0.006, i + 0.17, f"{row['variant_share']:.0%}", va="center",
                fontsize=7.5, color=INK2, bbox=box, zorder=3)
    ax.annotate("every function type carries\n20% of the leaderboard score", xy=(0.20, 2.0), xytext=(0.345, 2.0),
                fontsize=7.5, color=INK2, va="center", ha="left", linespacing=1.2,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.7, "shrinkA": 2, "shrinkB": 0})
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{NICE[s]}\n{int(t.loc[s, 'units'])} cells" for s in t.index], color=INK)
    plain_ticks(ax, "x", [0, 0.1, 0.2, 0.3, 0.4, 0.5], lambda v: f"{v:.0%}")
    ax.set_xlabel("Share of the benchmark")
    handles = [Rectangle((0, 0), 1, 1, color=NEUTRAL), Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(handles, ["share of protein-function cells", "share of variants to score (compute)"],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handlelength=1.2, handleheight=0.8,
              columnspacing=1.6, borderaxespad=0.3)
    save(fig, "fig1_structure")


# ------------------------------------------------------------- figure 2
def fig_error_coverage() -> None:
    E = pd.read_csv(RESULTS / "efficiency.csv")
    N = pd.read_csv(RESULTS / "naive.csv")
    T = pd.read_csv(RESULTS / "total_error.csv")
    P = pd.read_csv(RESULTS / "pairs.csv")
    err = E.groupby(["estimator", "n"])["rmse"].apply(rms).unstack(0)
    cov = E.groupby(["estimator", "n"])["coverage"].mean().unstack(0)
    naive = N[N.design == "srs_plain"].set_index("n")["rmse"]
    se_full = float(T.groupby("model")["se_full"].first().median())
    adj_gap = float(P.loc[P.adjacent, "delta"].abs().median())

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"wspace": 0.78})
    a.set_xscale("log")
    a.set_yscale("log")
    line(a, naive.index, naive.values, INK2, "D", "random assays, plain average")
    line(a, err.index, err["mean"], BLUE, "o", "stratified sample, weighted mean")
    line(a, err.index, err["diff"], ORANGE, "s", "+ difference estimator")
    line(a, err.index[err.index >= 20], err["reg_types"][err.index >= 20], AQUA, "^", "+ regression estimator")
    for level, text in ((se_full, "sampling error of\nthe full benchmark"),
                        (adj_gap, "median gap between\nleaderboard neighbours")):
        a.axhline(level, color=INK2, lw=0.9)
        a.annotate(text, xy=(1.02, level), xycoords=("axes fraction", "data"), fontsize=7.3,
                   color=INK2, va="center", ha="left", linespacing=1.15, annotation_clip=False)
    a.set_xlim(9, 165)
    a.set_ylim(0.0013, 0.09)
    plain_ticks(a, "x", [10, 20, 40, 80, 150], lambda v: f"{v:g}")
    plain_ticks(a, "y", [0.002, 0.005, 0.01, 0.02, 0.05], lambda v: f"{v:g}")
    a.set_xlabel("Protein-function cells scored (of 200)")
    a.set_ylabel("Root-mean-square error of the estimated score")
    a.set_title("a  Error of the estimate")


    line(b, cov.index, cov["mean"], BLUE, "o", "weighted mean")
    line(b, cov.index, cov["diff"], ORANGE, "s", "difference")
    line(b, cov.index[cov.index >= 15], cov["reg_types"][cov.index >= 15], AQUA, "^", "regression")
    b.axhline(0.95, color=INK2, lw=0.9)
    b.text(160, 0.9535, "nominal 95%", fontsize=7.3, color=INK2, ha="right", va="bottom")
    b.set_xscale("log")
    b.set_xlim(9, 165)
    b.set_ylim(0.86, 0.97)
    plain_ticks(b, "x", [10, 20, 40, 80, 150], lambda v: f"{v:g}")
    plain_ticks(b, "y", [0.86, 0.88, 0.90, 0.92, 0.94, 0.96], lambda v: f"{v:.0%}")
    b.set_xlabel("Protein-function cells scored (of 200)")
    b.set_ylabel("Intervals that contain the true score")
    b.set_title("b  Coverage of 95% intervals")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4,
               handlelength=2.0, columnspacing=1.6, fontsize=8)
    save(fig, "fig2_error_coverage")


# ------------------------------------------------------------- figure 3
def fig_fixed_subsets() -> None:
    C = pd.read_csv(RESULTS / "anchor_curve.csv")
    g = C.groupby("n")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.15), gridspec_kw={"wspace": 0.30})
    series = [("err_weighted", MAGENTA, "o", "weighted anchors"),
              ("err_factor", GREEN, "s", "factor model"),
              ("err_proxy", VIOLET, "^", "regression proxy")]
    for col, color, marker, label in series:
        line(a, g[col].mean().index, g[col].mean().values, color, marker, label, markevery=1)
    a.axhline(0, color=INK2, lw=0.9)
    a.text(3, 0.0185, "zero line: random samples are unbiased by design", fontsize=7.3, color=INK2,
           ha="left", va="center")
    a.set_ylim(-0.075, 0.024)
    plain_ticks(a, "y", [-0.06, -0.04, -0.02, 0.0, 0.02], lambda v: f"{v:+.2f}" if v else "0")
    a.set_xlabel("Protein-function cells scored (of 200)")
    a.set_ylabel("Mean error over 32 structure-aware models")
    a.set_title("a  Systematic error of fixed subsets")
    a.legend(loc="lower right", handlelength=2.0, labelspacing=0.3)

    for col, color, marker, label in series:
        line(b, g[col].apply(rms).index, g[col].apply(rms).values, color, marker, label)
    b.plot(g["se_diff"].apply(rms).index, g["se_diff"].apply(rms).values, color=INK2, lw=2.0,
           label="random sample,\ndifference estimator")
    b.set_yscale("log")
    b.set_ylim(0.0025, 0.09)
    plain_ticks(b, "y", [0.005, 0.01, 0.02, 0.05], lambda v: f"{v:g}")
    b.set_xlabel("Protein-function cells scored (of 200)")
    b.set_ylabel("Root-mean-square error")
    b.set_title("b  Error as the subset grows")
    b.legend(loc="upper right", handlelength=2.0, labelspacing=0.3)
    for ax in (a, b):
        ax.set_xlim(0, 104)
        plain_ticks(ax, "x", [20, 40, 60, 80, 100], lambda v: f"{v:g}")
    save(fig, "fig3_fixed_subsets")


# ------------------------------------------------------------- figure 4
def fig_pairs() -> None:
    P = pd.read_csv(RESULTS / "pairs.csv")
    from scipy.stats import norm
    d = P["delta"].abs().to_numpy()
    edges = np.logspace(np.log10(0.0008), np.log10(0.32), 22)
    mid = np.sqrt(edges[:-1] * edges[1:])
    which = np.digitize(d, edges) - 1
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    markers = ["o", "s", "^", "D"]
    for k, n in enumerate((20, 40, 80, 120)):
        p = norm.cdf(d / P[f"se_{n}"].to_numpy())
        y = np.array([p[which == i].mean() if (which == i).sum() >= 5 else np.nan for i in range(len(mid))])
        ok = ~np.isnan(y)
        line(ax, mid[ok], y[ok], RAMP4[k], markers[k], f"{n} cells", markersize=5.5)
    adj = float(P.loc[P.adjacent, "delta"].abs().median())
    fam = float(P.loc[P.same_family, "delta"].abs().median())
    for x, text, y, va in ((adj, "median gap between\nleaderboard neighbours", 0.995, "top"),
                           (fam, "median gap between\ncheckpoints of one family", 0.775, "top")):
        ax.axvline(x, color=INK2, lw=0.9, zorder=1)
        ax.text(x * 1.08, y, text, fontsize=7.3, color=INK2, ha="left", va=va, linespacing=1.15)
    ax.set_xscale("log")
    ax.set_xlim(0.0009, 0.3)
    ax.set_ylim(0.5, 1.005)
    plain_ticks(ax, "x", [0.001, 0.003, 0.01, 0.03, 0.1, 0.3], lambda v: f"{v:g}")
    plain_ticks(ax, "y", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], lambda v: f"{v:.0%}")
    ax.set_xlabel("True difference between two models on the full benchmark (Spearman)")
    ax.set_ylabel("Chance the subset orders them correctly")
    ax.legend(title="Shared stratified sample of", loc="lower right", handlelength=2.0, labelspacing=0.3,
              title_fontsize=8, alignment="left")
    save(fig, "fig4_pairs")


# ------------------------------------------------------------- figure 5
def fig_cost() -> None:
    C = pd.read_csv(RESULTS / "cost.csv")
    g = C.groupby(["cutoff", "n"]).agg(cost=("expected_cost_share", "mean"), rmse=("rmse", rms)).reset_index()
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    labels = {0: "score everything drawn", 1: "leave out the costliest cell",
              3: "leave out the 3 costliest", 5: "leave out the 5 costliest"}
    markers = ["o", "s", "^", "D"]
    for k, cut in enumerate((0, 1, 3, 5)):
        s = g[g.cutoff == cut].sort_values("cost")
        line(ax, s["cost"], s["rmse"], RAMP4[k], markers[k], labels[cut])
    s0 = g[g.cutoff == 0].sort_values("cost")
    for _, r in s0.iterrows():
        ax.text(r["cost"] * 1.06, r["rmse"] * 1.035, f"{int(r['n'])} cells", fontsize=7.3, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.03, 0.75)
    ax.set_ylim(0.006, 0.03)
    plain_ticks(ax, "x", [0.03, 0.05, 0.1, 0.2, 0.4, 0.7], lambda v: f"{v:.0%}")
    plain_ticks(ax, "y", [0.007, 0.01, 0.015, 0.02, 0.03], lambda v: f"{v:g}")
    ax.set_xlabel("Expected share of all 2.47 million variants that must be scored")
    ax.set_ylabel("Root-mean-square error")
    ax.legend(loc="lower left", handlelength=2.0, labelspacing=0.3)
    save(fig, "fig5_cost")


def main() -> None:
    style()
    fig_structure()
    fig_error_coverage()
    fig_fixed_subsets()
    fig_pairs()
    fig_cost()
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
