"""Fixed-subset ("anchor") baselines learned from reference models.

These are continuous-score analogues of the efficient-benchmarking methods
used for language models.  All three pick one deterministic subset of units
from the reference models' scores and never randomise, so they come without
a design-based error bar.

``weighted``  cluster the units by their reference-score profiles, keep the
              unit nearest each centroid, and weight it by the benchmark
              weight of its cluster (anchor points)
``factor``    same anchors, but fit a low-rank factor model of the reference
              scores, estimate the new model's factor scores on the anchors,
              impute every other unit and aggregate (the analogue of
              IRT-based estimators)
``proxy``     greedy forward selection of units so that a ridge regression on
              their scores predicts the full-benchmark score of the reference
              models, judged by leave-one-model-out error
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def embed(Yref: np.ndarray, dim: int = 10) -> np.ndarray:
    """Low-dimensional profile of every unit across reference models."""
    M = Yref - Yref.mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    k = min(dim, len(S))
    return U[:, :k] * S[:k]


def kmeans_anchors(Yref: np.ndarray, w: np.ndarray, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Anchor units and their weights (cluster mass under the benchmark weights)."""
    E = embed(Yref)
    km = KMeans(n_clusters=n, n_init=10, random_state=seed).fit(E, sample_weight=w)
    anchors = np.empty(n, dtype=int)
    mass = np.empty(n)
    for c in range(n):
        members = np.flatnonzero(km.labels_ == c)
        d = ((E[members] - km.cluster_centers_[c]) ** 2).sum(1)
        anchors[c] = members[int(np.argmin(d))]
        mass[c] = w[members].sum()
    return anchors, mass


def weighted_estimate(y: np.ndarray, anchors: np.ndarray, mass: np.ndarray) -> float:
    return float(mass @ y[anchors])


def _factors(Yref: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit means and a unit-by-factor loading matrix with a constant column."""
    mu = Yref.mean(1)
    M = Yref - mu[:, None]
    M = M - M.mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    V = np.hstack([np.ones((Yref.shape[0], 1)), U[:, :rank] * S[:rank]])
    return mu, V


def factor_estimate(y: np.ndarray, Yref: np.ndarray, w: np.ndarray, anchors: np.ndarray,
                    rank: int, ridge: float = 1e-6) -> float:
    """Impute non-anchor units from a rank-``rank`` factor model, then aggregate."""
    rank = int(max(0, min(rank, len(anchors) - 2, Yref.shape[1] - 1)))
    mu, V = _factors(Yref, rank)
    A = V[anchors]
    coef = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ (y[anchors] - mu[anchors]))
    yhat = mu + V @ coef
    yhat[anchors] = y[anchors]
    return float(w @ yhat)


def choose_rank(Yref: np.ndarray, w: np.ndarray, anchors: np.ndarray,
                ranks=(0, 1, 2, 3, 5, 8), folds: int = 5, seed: int = 0) -> tuple[int, float]:
    """Pick the factor rank by cross-validation over reference models.

    Returns the rank and the cross-validated root-mean-square error at that
    rank, which is the only error bar the method can offer for a new model."""
    K = Yref.shape[1]
    perm = np.random.default_rng(seed).permutation(K)
    theta = w @ Yref
    best, best_err = 0, np.inf
    for r in ranks:
        if r > len(anchors) - 2:
            continue
        err = 0.0
        for f in range(folds):
            test = perm[f::folds]
            train = np.setdiff1d(perm, test)
            for k in test:
                err += (factor_estimate(Yref[:, k], Yref[:, train], w, anchors, r) - theta[k]) ** 2
        if err < best_err:
            best, best_err = r, err
    return best, float(np.sqrt(best_err / K))


def factor_group_cv(Yref: np.ndarray, w: np.ndarray, anchors: np.ndarray, rank: int,
                    groups: np.ndarray, folds: int = 5, seed: int = 0) -> float:
    """Cross-validated error of the factor estimate when whole groups of
    reference models (families) are held out together."""
    uniq = np.unique(groups)
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {g: i % folds for i, g in zip(range(len(uniq)), uniq[order])}
    fold = np.array([fold_of[g] for g in groups])
    theta = w @ Yref
    err = 0.0
    for f in range(folds):
        test = np.flatnonzero(fold == f)
        train = np.flatnonzero(fold != f)
        for k in test:
            err += (factor_estimate(Yref[:, k], Yref[:, train], w, anchors, rank) - theta[k]) ** 2
    return float(np.sqrt(err / Yref.shape[1]))


def greedy_proxy(Yref: np.ndarray, w: np.ndarray, n_max: int, lam: float = 0.1,
                 intercept_scale: float = 10.0) -> list[int]:
    """Forward selection path of units for a ridge proxy of the benchmark score.

    Works in the dual (models x models): with G = Y_S Y_S^T + c^2 11^T + lam I,
    the leave-one-model-out residual of model i is (G^-1 t)_i / (G^-1)_ii.
    Adding a unit is a rank-one update, so every candidate is scored in O(K^2).
    """
    N, K = Yref.shape
    t = w @ Yref
    Ainv = np.linalg.inv(intercept_scale**2 * np.ones((K, K)) + lam * np.eye(K))
    chosen: list[int] = []
    available = np.ones(N, dtype=bool)
    for _ in range(min(n_max, N)):
        Z = Yref @ Ainv  # (N, K): rows are y_j^T Ainv
        denom = 1.0 + np.einsum("jk,jk->j", Z, Yref)
        At = Ainv @ t
        zt = Z @ t  # y_j^T Ainv t
        # (Ainv - z z^T/denom) t  and its diagonal, for every candidate j
        num = At[None, :] - Z * (zt / denom)[:, None]
        diag = np.diag(Ainv)[None, :] - Z**2 / denom[:, None]
        loo = (num / diag) ** 2
        score = loo.mean(1)
        score[~available] = np.inf
        j = int(np.argmin(score))
        chosen.append(j)
        available[j] = False
        z = Z[j]
        Ainv = Ainv - np.outer(z, z) / denom[j]
    return chosen


def _ridge(A: np.ndarray, t: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    Ac = A - A.mean(0)
    U, s, Vt = np.linalg.svd(Ac, full_matrices=False)
    coef = Vt.T @ ((s / (s**2 + lam)) * (U.T @ (t - t.mean())))
    return coef, float(t.mean() - A.mean(0) @ coef)


def proxy_fit(Yref: np.ndarray, w: np.ndarray, subset, lams=(1e-3, 1e-2, 1e-1, 1.0),
              groups: np.ndarray | None = None) -> dict:
    """Ridge regression of the full-benchmark score on the subset's scores.

    The penalty is chosen by leave-one-model-out error.  Returns a dict with
    the coefficients, the intercept, the penalty, the leave-one-model-out
    root-mean-square error and, when ``groups`` is given, the error when whole
    groups of reference models (families) are left out together.  These
    errors are the only error bars the method can offer for a new model."""
    S = np.asarray(subset)
    A = Yref[S].T  # models x subset
    t = w @ Yref
    Ac = A - A.mean(0)
    tc = t - t.mean()
    U, s, Vt = np.linalg.svd(Ac, full_matrices=False)
    best = None
    for lam in lams:
        d = s**2 / (s**2 + lam)
        Hdiag = (U**2 * d).sum(1) + 1.0 / len(t)
        resid = tc - U @ (d * (U.T @ tc))
        loo = np.mean((resid / np.clip(1.0 - Hdiag, 1e-9, None)) ** 2)
        if best is None or loo < best[0]:
            best = (loo, lam)
    loo, lam = best
    coef, b0 = _ridge(A, t, lam)
    out = {"coef": coef, "intercept": b0, "lam": lam, "loo_rmse": float(np.sqrt(loo))}
    if groups is not None:
        err = 0.0
        for g in np.unique(groups):
            hold = groups == g
            c, b = _ridge(A[~hold], t[~hold], lam)
            err += float(((b + A[hold] @ c - t[hold]) ** 2).sum())
        out["group_rmse"] = float(np.sqrt(err / len(t)))
    return out


def proxy_estimate(y: np.ndarray, subset, coef: np.ndarray, intercept: float) -> float:
    return float(intercept + y[np.asarray(subset)] @ coef)
