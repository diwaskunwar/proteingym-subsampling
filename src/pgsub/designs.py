"""Allocation of a sample across strata, and stratified random draws.

All designs here are stratified simple random sampling without replacement:
within each stratum every subset of the allocated size is equally likely.
What differs between designs is only how many units each stratum receives.
"""
from __future__ import annotations

import numpy as np


def minima(n: int, N_h: np.ndarray) -> np.ndarray:
    """Smallest allowed allocation: two units per stratum when the budget
    permits (so that a variance can be estimated), otherwise one."""
    N_h = np.asarray(N_h)
    base = 2 if n >= 2 * len(N_h) else 1
    lo = np.minimum(base, N_h)
    if lo.sum() > n:
        raise ValueError(f"n={n} is too small for {len(N_h)} strata")
    return lo


def _fill(n: int, N_h: np.ndarray, score_h: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Give every stratum its minimum, then share the rest in proportion to
    ``score_h`` with caps at N_h, rounding by largest remainders."""
    N_h = np.asarray(N_h, dtype=float)
    score_h = np.asarray(score_h, dtype=float)
    target = lo.astype(float)
    rem = float(n - lo.sum())
    free = target < N_h - 1e-12
    while rem > 1e-9 and free.any():
        share = np.where(free, score_h, 0.0)
        if share.sum() <= 0:
            share = free.astype(float)
        new = np.minimum(target + rem * share / share.sum(), N_h)
        rem -= float((new - target).sum())
        target = new
        free = target < N_h - 1e-12
    alloc = np.floor(target + 1e-9).astype(int)
    left = int(n - alloc.sum())
    for h in np.argsort(-(target - alloc), kind="stable"):
        if left <= 0:
            break
        if alloc[h] < N_h[h]:
            alloc[h] += 1
            left -= 1
    h = 0
    while left > 0:  # only reachable when caps bind after rounding
        if alloc[h % len(alloc)] < N_h[h % len(alloc)]:
            alloc[h % len(alloc)] += 1
            left -= 1
        h += 1
    return alloc


def allocate(n: int, N_h, method: str = "equal", a_h=None) -> np.ndarray:
    """Number of units to draw from each stratum.

    method
        ``proportional``  n_h proportional to stratum size N_h
        ``equal``         the same number from every stratum
        ``neyman``        minimises sum_h a_h / n_h, where a_h = W_h^2 S_h^2 is
                          the variance contribution of stratum h per unit
                          sampled.  The integer solution is found greedily,
                          which is exact for a separable convex objective.
    """
    N_h = np.asarray(N_h, dtype=int)
    n = int(min(n, N_h.sum()))
    lo = minima(n, N_h)
    if method == "proportional":
        return _fill(n, N_h, N_h.astype(float), lo)
    if method == "equal":
        return _fill(n, N_h, np.ones(len(N_h)), lo)
    if method == "neyman":
        if a_h is None:
            raise ValueError("neyman allocation needs a_h")
        a_h = np.asarray(a_h, dtype=float)
        if not np.isfinite(a_h).all() or a_h.sum() <= 0:
            return _fill(n, N_h, np.ones(len(N_h)), lo)
        alloc = lo.copy()
        while alloc.sum() < n:
            gain = a_h * (1.0 / alloc - 1.0 / (alloc + 1.0))
            gain[alloc >= N_h] = -np.inf
            alloc[int(np.argmax(gain))] += 1
        return alloc
    raise ValueError(f"unknown allocation method {method!r}")


def allocate_cost(budget: float, N_h, a_h, c_h, lo=None) -> np.ndarray:
    """Greedy cost-aware allocation: repeatedly add the unit that buys the
    largest variance reduction per unit of expected cost, until the expected
    cost sum_h n_h c_h would exceed ``budget``."""
    N_h = np.asarray(N_h, dtype=int)
    a_h = np.asarray(a_h, dtype=float)
    c_h = np.asarray(c_h, dtype=float)
    alloc = np.minimum(1, N_h) if lo is None else np.asarray(lo, dtype=int).copy()
    spent = float((alloc * c_h).sum())
    while True:
        gain = a_h * (1.0 / alloc - 1.0 / (alloc + 1.0)) / c_h
        gain[(alloc >= N_h) | (spent + c_h > budget)] = -np.inf
        h = int(np.argmax(gain))
        if not np.isfinite(gain[h]):
            return alloc
        alloc[h] += 1
        spent += c_h[h]


def draw(rng: np.random.Generator, idx: list[np.ndarray], n_h) -> np.ndarray:
    """One stratified sample: positions of the selected units."""
    parts = [rng.choice(ix, size=int(k), replace=False) for ix, k in zip(idx, n_h)]
    return np.sort(np.concatenate(parts))


def draw_many(rng: np.random.Generator, idx: list[np.ndarray], n_h, R: int) -> list[np.ndarray]:
    """R independent stratified samples.  Returns, per stratum, an (R, n_h)
    array of unit positions."""
    out = []
    for ix, k in zip(idx, n_h):
        k = int(k)
        if k >= len(ix):
            out.append(np.broadcast_to(ix, (R, len(ix))))
        else:
            order = np.argsort(rng.random((R, len(ix))), axis=1)[:, :k]
            out.append(ix[order])
    return out
