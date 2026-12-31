"""
From raw forecasts to the published ones.

  pool      weighted product of the two forecasters, weights fitted on the season before
  sinkhorn  a finish table where every place is taken by exactly one car
  conformal sets that contain the true class 90% of the time, with the threshold
            corrected after each race (adaptive conformal inference)
"""

import numpy as np
from scipy.optimize import minimize

ALPHA, GAMMA = 0.10, 0.03


def nll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))


def pool(ps, w):
    z = sum(wi * np.log(np.clip(p, 1e-6, 1)) for wi, p in zip(w, ps))
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit_pool(races):
    """races: list of ([p1, p2, ...], y). Weights are positive and need not sum to one,
    so they also sharpen or soften the result (temperature)."""
    k = len(races[0][0])
    cost = lambda t: np.mean([nll(pool(ps, np.exp(t)), y).mean() for ps, y in races])
    return np.exp(minimize(cost, np.full(k, np.log(1 / k)), method="Nelder-Mead").x)


def sinkhorn(p, laps, rounds=12, entrants=20):
    """p: rows x 21 (20 places + DNF). Within a lap, places 1..n each hold one running car.
    The last place class means "P20 or lower", so it has room for every car beyond the 19th."""
    room = np.r_[np.ones(19), max(1, entrants - 19)]
    out = p.copy()
    for lap in np.unique(laps):
        i = laps == lap
        m = out[i].copy()
        for _ in range(rounds):
            s = m[:, :20].sum(0)
            m[:, :20] /= np.maximum(s / room, 1.0)     # no place can hold more cars than it has room for
            m /= m.sum(1, keepdims=True)
        out[i] = m
    return out


def threshold(scores, alpha):
    n = len(scores)
    return float(np.quantile(scores, min(1, np.ceil((n + 1) * (1 - alpha)) / n)))


def conformal(calibration, stream):
    """
    calibration: list of (p, y) from the season before. stream: list of (p, y) for this season in order.
    Returns one boolean set matrix per race. Race k's threshold uses races before k only.
    """
    scores = [1 - p[np.arange(len(y)), y] for p, y in calibration]
    alpha, sets = ALPHA, []
    for p, y in stream:
        q = threshold(np.concatenate(scores), float(np.clip(alpha, 0.01, 0.5)))
        s = (1 - p) <= q
        s[np.arange(len(p)), p.argmax(1)] = True
        sets.append(s)
        known = y >= 0
        if known.any():
            miss = 1 - s[known, :][np.arange(known.sum()), y[known]].mean()
            alpha += GAMMA * (ALPHA - miss)
            scores.append(1 - p[known][np.arange(known.sum()), y[known]])
    return sets
