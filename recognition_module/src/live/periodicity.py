"""Self-similarity helpers shared by the set tracker and counters A / A-raw (Stage 11 R2).

All functions take a (N, D) array of feature vectors sampled every `dt` seconds (oldest first).

    ssm(X)                     centred-cosine self-similarity map (N, N): the buffer mean is removed first
                               (without it all GCN vectors point roughly the same way and the map is flat)
    lag_profile(S)             d[L] = mean of the L-th diagonal of S, L = 1 .. N-1 (row autocorrelation of
                               the map, averaged over rows)
    period(X, dt)              strongest repeat of the map: among the local maxima of d within
                               [0.8 s, min(8 s, 2/3 of the buffer)], the shortest lag whose value is within 10%
                               of the highest (multiples of the period repeat equally well), or None
    periodicity_score(X, dt)   how strongly the buffer repeats: max over lags L in [0.8 s, half the buffer] of
                               d[L] - min(d[1..L]) (a dip at half a period and a return at one period);
                               ~0 for non-repeating motion, ~1-1.6 for clean reps (Fit3D s03 traces)
"""
from __future__ import annotations

import numpy as np

PERIOD_MIN_S = 0.8
PERIOD_MAX_S = 8.0
PERIOD_MAX_FRAC = 2 / 3     # a period longer than 2/3 of the buffer cannot be seen twice in it
FUNDAMENTAL_TOL = 0.1       # a local maximum within 10% of the strongest counts as "as strong"


def ssm(X: np.ndarray) -> np.ndarray:
    Z = np.asarray(X, float)
    Z = Z - Z.mean(0, keepdims=True)
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    return Z @ Z.T


def lag_profile(S: np.ndarray) -> np.ndarray:
    n = len(S)
    return np.array([np.diagonal(S, L).mean() for L in range(1, n)]) if n > 1 else np.zeros(0)


def period(X: np.ndarray, dt: float, S: np.ndarray | None = None) -> float | None:
    if len(X) < 4:
        return None
    d = lag_profile(ssm(X) if S is None else S)
    lags = np.arange(1, len(d) + 1) * dt
    hi = min(PERIOD_MAX_S, PERIOD_MAX_FRAC * len(X) * dt)
    peaks = [i for i in range(1, len(d) - 1)
             if PERIOD_MIN_S <= lags[i] <= hi and d[i] >= d[i - 1] and d[i] >= d[i + 1]]
    if not peaks:
        return None
    top = max(d[i] for i in peaks)
    # multiples of the period repeat as well as the period itself: the shortest lag that is (nearly) as
    # strong as the strongest one is the period (PLAN.md addendum 1, A1.5)
    tol = FUNDAMENTAL_TOL * abs(top)
    return float(lags[min(i for i in peaks if d[i] >= top - tol)])


def periodicity_score(X: np.ndarray, dt: float) -> float:
    if len(X) < 8:
        return 0.0
    d = lag_profile(ssm(X))
    lags = np.arange(1, len(d) + 1) * dt
    hi = lags[-1] / 2
    run_min, best = np.inf, 0.0
    for i, L in enumerate(lags):
        run_min = min(run_min, d[i])
        if PERIOD_MIN_S <= L <= hi:
            best = max(best, d[i] - run_min)
    return float(best)
