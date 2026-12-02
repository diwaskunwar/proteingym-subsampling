"""Estimators of the full-benchmark score from a stratified sample of units.

Notation.  Stratum h has N_h units and weight W_h in the target (W_h = 1/5 for
ProteinGym).  A sample holds n_h of them; f_h = n_h / N_h.

``mean``  stratified mean                 sum_h W_h ybar_h
``diff``  difference estimator            sum_h W_h [ybar_h + (Xbar_h - xbar_h) b]
          with a coefficient b fixed in advance; exactly unbiased for any b
``reg``   combined regression estimator   same form with b estimated from the
          sample by the variance-minimising pooled coefficient (Cochran 1977,
          section 7.10); approximately unbiased

x is auxiliary information known for every unit of the benchmark: here it is
built from the published per-assay scores of other models.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .designs import draw_many


@dataclass(frozen=True)
class Population:
    """Sampling frame: unit positions per stratum and stratum weights."""

    idx: list[np.ndarray]
    W_h: np.ndarray

    @property
    def N_h(self) -> np.ndarray:
        return np.array([len(ix) for ix in self.idx])

    @classmethod
    def from_strata(cls, strata: np.ndarray, W_h=None) -> "Population":
        codes = np.unique(strata)
        idx = [np.flatnonzero(strata == h) for h in codes]
        W = np.full(len(idx), 1.0 / len(idx)) if W_h is None else np.asarray(W_h, float)
        return cls(idx=idx, W_h=W)

    def unit_weights(self, N: int) -> np.ndarray:
        w = np.zeros(N)
        for ix, W in zip(self.idx, self.W_h):
            w[ix] = W / len(ix)
        return w


def exact_variance(y: np.ndarray, pop: Population, n_h) -> float:
    """Design variance of the stratified mean of y under stratified simple
    random sampling without replacement.  Apply it to residuals y - x b to get
    the variance of the difference estimator."""
    v = 0.0
    for ix, W, n in zip(pop.idx, pop.W_h, n_h):
        N = len(ix)
        if n >= N or N < 2:
            continue
        v += W**2 * (1.0 - n / N) * np.var(y[ix], ddof=1) / n
    return float(v)


def stratum_variances(y: np.ndarray, pop: Population) -> np.ndarray:
    """Population variance S_h^2 of y in every stratum."""
    return np.array([np.var(y[ix], ddof=1) if len(ix) > 1 else 0.0 for ix in pop.idx])


def optimal_beta(y: np.ndarray, X: np.ndarray, pop: Population, n_h) -> np.ndarray:
    """Population value of the variance-minimising pooled coefficient for the
    allocation n_h (what the regression estimator estimates from a sample)."""
    X = np.atleast_2d(X.T).T
    p = X.shape[1]
    Sxx = np.zeros((p, p))
    Sxy = np.zeros(p)
    for ix, W, n in zip(pop.idx, pop.W_h, n_h):
        N = len(ix)
        if n >= N or N < 2:
            continue
        a = W**2 * (1.0 - n / N) / n
        xc = X[ix] - X[ix].mean(0)
        yc = y[ix] - y[ix].mean()
        Sxx += a * xc.T @ xc / (N - 1)
        Sxy += a * xc.T @ yc / (N - 1)
    if not Sxx.any():
        return np.zeros(p)
    return np.linalg.solve(Sxx + 1e-12 * np.eye(p), Sxy)


def estimate(ys: list[np.ndarray], xs: list[np.ndarray] | None, Xbar_h: np.ndarray | None,
             N_h: np.ndarray, W_h: np.ndarray, beta_fixed: np.ndarray | None = None,
             level: float = 0.95) -> dict[str, np.ndarray]:
    """Compute all estimators from sample data.

    ys[h]   array (..., n_h) of the target model's scores on the sampled units
    xs[h]   array (..., n_h, p) of auxiliary values on the same units, or None
    Xbar_h  array (H, p) of population means of the auxiliaries per stratum

    Leading dimensions are broadcast, so one call can evaluate many samples.
    Returns a dict with, for each estimator available, the estimate, its
    estimated variance and the half-width of the confidence interval.
    """
    H = len(ys)
    lead = np.broadcast_shapes(*[y.shape[:-1] for y in ys])
    n_h = np.array([y.shape[-1] for y in ys])
    f_h = n_h / np.asarray(N_h, float)
    sampled = [h for h in range(H) if n_h[h] < N_h[h]]
    dfe = int(sum(n_h[h] - 1 for h in sampled))

    ybar = [y.mean(-1) for y in ys]
    est_mean = sum(W_h[h] * ybar[h] for h in range(H)) + np.zeros(lead)
    var_mean = np.zeros(lead)
    for h in sampled:
        if n_h[h] > 1:
            var_mean = var_mean + W_h[h] ** 2 * (1 - f_h[h]) * ys[h].var(-1, ddof=1) / n_h[h]
        else:
            var_mean = var_mean + np.nan
    out = {"mean": est_mean, "mean_var": var_mean}
    tq = stats.t.ppf(0.5 + level / 2, dfe) if dfe > 0 else np.nan
    out["mean_hw"] = tq * np.sqrt(var_mean)
    out["dfe"] = np.asarray(dfe)
    if xs is None:
        return out

    p = xs[0].shape[-1]
    xbar = [x.mean(-2) for x in xs]

    def assisted(beta, leverage=None):  # beta: (..., p)
        est = np.zeros(lead)
        var = np.zeros(lead)
        for h in range(H):
            adj = ((Xbar_h[h] - xbar[h]) * beta).sum(-1)
            est = est + W_h[h] * (ybar[h] + adj)
        for h in sampled:
            e = (ys[h] - ybar[h][..., None]) - ((xs[h] - xbar[h][..., None, :]) * beta[..., None, :]).sum(-1)
            if leverage is not None:
                e = e / np.clip(1.0 - leverage[h], 0.05, None)
            if n_h[h] > 1:
                var = var + W_h[h] ** 2 * (1 - f_h[h]) * (e**2).sum(-1) / (n_h[h] - 1) / n_h[h]
            else:
                var = var + np.nan
        return est, var

    if beta_fixed is not None:
        b = np.broadcast_to(np.asarray(beta_fixed, float), lead + (p,))
        est, var = assisted(b)
        out.update({"diff": est, "diff_var": var, "diff_hw": tq * np.sqrt(var)})

    Sxx = np.zeros(lead + (p, p))
    Sxy = np.zeros(lead + (p,))
    a_h = {}
    for h in sampled:
        if n_h[h] < 2:
            continue
        a_h[h] = W_h[h] ** 2 * (1 - f_h[h]) / (n_h[h] * (n_h[h] - 1))
        xc = xs[h] - xbar[h][..., None, :]
        yc = ys[h] - ybar[h][..., None]
        Sxx = Sxx + a_h[h] * np.einsum("...ip,...iq->...pq", xc, xc)
        Sxy = Sxy + a_h[h] * np.einsum("...ip,...i->...p", xc, yc)
    if dfe - p > 0 and len(a_h) == len(sampled):
        ridge = 1e-10 * np.eye(p) * (np.trace(Sxx, axis1=-2, axis2=-1)[..., None, None] + 1e-300)
        Sinv = np.linalg.inv(Sxx + ridge)
        beta = np.einsum("...pq,...q->...p", Sinv, Sxy)
        # The coefficient is fitted on the same sample, so plain residuals are
        # too small.  Each residual is inflated by its leverage (the "HC3"
        # correction), which restores interval coverage in small samples.
        lev = {h: a_h[h] * np.einsum("...ip,...pq,...iq->...i",
                                     xs[h] - xbar[h][..., None, :], Sinv,
                                     xs[h] - xbar[h][..., None, :]) for h in sampled}
        est, var = assisted(beta, leverage=lev)
        tq_r = stats.t.ppf(0.5 + level / 2, dfe - p)
        out.update({"reg": est, "reg_var": var, "reg_hw": tq_r * np.sqrt(var), "reg_beta": beta})
    return out


def simulate(y: np.ndarray, X: np.ndarray | None, pop: Population, n_h, rng: np.random.Generator,
             R: int = 2000, beta_fixed: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Draw R stratified samples from the full benchmark and evaluate every
    estimator on each.  ``y`` holds the target model's score on every unit."""
    samples = draw_many(rng, pop.idx, n_h, R)
    ys = [y[s] for s in samples]
    if X is None:
        return estimate(ys, None, None, pop.N_h, pop.W_h)
    X = np.atleast_2d(X.T).T
    xs = [X[s] for s in samples]
    Xbar_h = np.stack([X[ix].mean(0) for ix in pop.idx])
    return estimate(ys, xs, Xbar_h, pop.N_h, pop.W_h, beta_fixed=beta_fixed)


def auxiliaries(Yref: np.ndarray, pop: Population, n_pc: int = 0) -> np.ndarray:
    """Auxiliary variables for every unit, built from reference models.

    Column 0 is the consensus score: the mean over reference models.  With
    ``n_pc`` > 0, the leading principal components of the reference scores,
    centred within stratum, are appended.
    """
    cons = Yref.mean(1, keepdims=True)
    if n_pc <= 0:
        return cons
    M = Yref - Yref.mean(1, keepdims=True)  # remove unit difficulty
    for ix in pop.idx:  # and the remaining stratum-by-model interaction mean
        M[ix] = M[ix] - M[ix].mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    k = min(n_pc, len(S))
    return np.hstack([cons, U[:, :k] * S[:k]])
