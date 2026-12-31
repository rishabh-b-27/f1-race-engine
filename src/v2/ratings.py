"""
Learned driver and car strength: a Kalman filter over two parts that only ever
show up added together.

    pace of driver d in race r (% off the field) = car[team] + skill[d] + noise

Each car drifts from race to race as teams bring upgrades, and is re-drawn more
widely over the winter. Driver skill drifts slowly. Team mates share a car, so
their gap identifies skill, and drivers who change teams tie the cars together.

Two measurements arrive per weekend: qualifying gap (before the race) and race
pace from the pace model (after it). A forecast for race r only ever uses the
state after qualifying for r, so nothing from the race itself leaks in.

The noise levels are not hand-set. They maximise the likelihood of the
filter's own one-step-ahead predictions on past seasons.
"""

import numpy as np
from scipy.optimize import minimize

LINEAGE = {"AlphaTauri": "RB team", "RB": "RB team", "Racing Bulls": "RB team",
           "Alfa Romeo Racing": "Sauber", "Alfa Romeo": "Sauber", "Audi": "Sauber", "Kick Sauber": "Sauber", "Sauber": "Sauber"}

# log standard deviations: car drift, winter reset, skill drift, qualifying noise, race noise
START = np.log([0.10, 0.35, 0.02, 0.35, 0.35])
SKILL_SD, CAR_SD = 0.25, 0.7


def team_id(team):
    return LINEAGE.get(team, team)


class Filter:
    def __init__(self, theta=START):
        self.car_q, self.winter, self.skill_q, self.quali_r, self.race_r = np.exp(theta) ** 2
        self.ix, self.m, self.P = {}, np.zeros(0), np.zeros((0, 0))
        self.season, self.loglik = None, 0.0

    def _index(self, key, sd):
        if key not in self.ix:
            n = len(self.m)
            self.ix[key] = n
            self.m = np.append(self.m, 0.0)
            P = np.zeros((n + 1, n + 1))
            P[:n, :n], P[n, n] = self.P, sd ** 2
            self.P = P
        return self.ix[key]

    def advance(self, season):
        """Move the state forward to the next race weekend."""
        new_season = self.season is not None and season != self.season
        for (kind, _), i in self.ix.items():
            self.P[i, i] += (self.car_q + (self.winter if new_season else 0)) if kind == "car" else self.skill_q
        self.season = season

    def observe(self, entries, pace, noise):
        """entries: driver -> team. pace: driver -> % off the field, lower is faster."""
        ds = [d for d in entries if d in pace and np.isfinite(pace[d])]
        if len(ds) < 4:
            return
        y = np.array([pace[d] for d in ds])
        y = y - np.median(y)
        y = np.clip(y, -3, 3)                       # a spin in qualifying is not a slow car
        pairs = [(self._index(("car", team_id(entries[d])), CAR_SD), self._index(("skill", d), SKILL_SD)) for d in ds]
        H = np.zeros((len(ds), len(self.m)))
        for r, (c, s) in enumerate(pairs):
            H[r, c] = H[r, s] = 1.0
        # The field's centre is arbitrary, so give it its own wide variance.
        S = H @ self.P @ H.T + noise * np.eye(len(ds)) + 1.0
        e = y - H @ self.m
        K = np.linalg.solve(S, H @ self.P).T
        _, logdet = np.linalg.slogdet(S)
        self.loglik -= 0.5 * (e @ np.linalg.solve(S, e) + logdet + len(ds) * np.log(2 * np.pi))
        self.m = self.m + K @ e
        self.P = self.P - K @ H @ self.P

    def table(self, entries):
        """Current belief for each entered driver, centred on this grid."""
        rows = {}
        for d, t in entries.items():
            c, s = self._index(("car", team_id(t)), CAR_SD), self._index(("skill", d), SKILL_SD)
            var = self.P[c, c] + self.P[s, s] + 2 * self.P[c, s]
            rows[d] = {"car": self.m[c], "skill": self.m[s], "sd": float(np.sqrt(max(var, 0))),
                       "skillSd": float(np.sqrt(max(self.P[s, s], 0)))}
        for k in ("car", "skill"):
            mean = np.mean([r[k] for r in rows.values()])
            for r in rows.values():
                r[k] = float(r[k] - mean)
        return rows


def run(weekends, theta=START):
    """
    weekends: list of dicts with season, entries, quali and race pace.
    Returns the pre-race belief (after qualifying) for every weekend, and the filter.
    """
    f, before = Filter(theta), []
    for w in weekends:
        f.advance(w["season"])
        f.observe(w["entries"], w["quali"], f.quali_r)
        before.append(f.table(w["entries"]))
        f.observe(w["entries"], w["race"], f.race_r)
    return before, f


def season_by_season(weekends):
    """Beliefs before every race, with each season's noise levels fitted on earlier seasons only."""
    before, theta = [], START
    for year in sorted({w["season"] for w in weekends}):
        past = [w for w in weekends if w["season"] < year]
        theta = fit_noise(past) if past else START
        before += run([w for w in weekends if w["season"] <= year], theta)[0][len(past):]
    return before, theta


def fit_noise(weekends):
    """Maximum-likelihood noise levels, from past weekends only."""
    prior = lambda th: 0.5 * np.sum(((th - START) / 1.0) ** 2)
    res = minimize(lambda th: prior(th) - run(weekends, th)[1].loglik, START, method="Nelder-Mead",
                   options={"maxiter": 250, "xatol": 0.02, "fatol": 0.1})
    return res.x
