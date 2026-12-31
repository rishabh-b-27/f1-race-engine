"""
Tyre wear the strategist can trust.

The live pace model fits wear from one race. Tyres that few cars have run get wear
rates close to noise, sometimes negative, which would mean a tyre gets faster with age.
Plans that run such a tyre for 25 laps then look far better than they are.

This learns typical wear from every dry race of earlier seasons at once. Comparing cars on the same
lap of the same race removes fuel burn and track evolution, and a driver effect per race
removes car speed, so what is left is tyre type and age. The live fit then moves the
typical value in proportion to how many laps that tyre has done in this race.

Planned wear is a straight line. History shows wear flattening on very old tyres, but only
cars whose tyres were holding up stayed out that long, so trusting the curve makes old
tyres look better than they are.
"""

import numpy as np
import pandas as pd

DRY = ("SOFT", "MEDIUM", "HARD")
TRUST = 200.0     # clean laps on a tyre before this race counts as much as history
FLOOR = 0.4       # wear is never less than this share of typical


def _demean(v, groups, rounds=30):
    v = v.copy()
    for _ in range(rounds):
        for g in groups:
            v -= (np.bincount(g, v) / np.bincount(g))[g]
    return v


def typical(races):
    """Fresh pace against a new Medium, and wear per lap and per lap squared, for each dry tyre."""
    rows = []
    for k, r in enumerate(races):
        f = r["frame"]
        d = f[f["Clean"] & f["Compound"].isin(DRY) & (f["FieldWetShare"] == 0) & (f["GapToAhead"].fillna(9) > 1.0)]
        rows.append(d[["Driver", "LapNumber", "Compound", "TyreLife", "LapTimeS"]].assign(race=k, base=d["LapTimeS"].median()))
    d = pd.concat(rows)
    d = d[d["TyreLife"].between(1, 40)]
    lap = pd.factorize(d["race"].astype(str) + "_" + d["LapNumber"].astype(str))[0]
    who = pd.factorize(d["race"].astype(str) + "_" + d["Driver"])[0]
    y = _demean(100 * (d["LapTimeS"] / d["base"]).to_numpy(float), (lap, who))   # % of a lap
    cols = []
    age = d["TyreLife"].to_numpy(float)
    for c in DRY:
        on = (d["Compound"] == c).to_numpy(float)
        if c != "MEDIUM":
            cols.append(on)
        cols += [on * age, on * age ** 2 / 20]
    X = np.column_stack([_demean(c, (lap, who)) for c in cols])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return {"SOFT": {"offset": b[0], "deg": b[1], "quad": b[2] / 20},
            "MEDIUM": {"offset": 0.0, "deg": b[3], "quad": b[4] / 20},
            "HARD": {"offset": b[5], "deg": b[6], "quad": b[7] / 20}, "laps": int(len(d))}


def wear(t, age):
    return t["deg"] * age + t["quad"] * age ** 2


def plan(p, used, base):
    """
    p: live fit at some lap. used: compound -> (clean laps so far, their mean tyre age).
    Returns offset, deg and quad for the strategist, in seconds.
    """
    s = p["base"] / 100
    out = {"offset": dict(p["offset"]), "deg": dict(p["deg"]), "quad": dict(p["quad"])}
    live = {c: {"deg": p["deg"][c], "quad": p["quad"][c]} for c in DRY}
    n = {c: used.get(c, (0, 0))[0] for c in DRY}
    ref = max(DRY, key=lambda c: n[c])
    at = lambda c, a: p["offset"][c] + wear(live[c], a)
    # Total wear over 20 laps: history, moved by this race.
    w20 = {}
    for c in DRY:
        k = n[c] / (n[c] + TRUST)
        w20[c] = max(k * wear(live[c], 20) + (1 - k) * s * wear(base[c], 20), FLOOR * s * wear(base[c], 20))
    for c in DRY:
        out["deg"][c], out["quad"][c] = w20[c] / 20, 0.0
    new = lambda c, a: out["deg"][c] * a + out["quad"][c] * a ** 2
    # Keep the pace this race has actually shown at the ages it was shown.
    a = used.get(ref, (0, 10))[1]
    out["offset"][ref] = at(ref, a) - new(ref, a)
    for c in DRY:
        if c == ref:
            continue
        hist = out["offset"][ref] + s * (base[c]["offset"] - base[ref]["offset"])
        k, a = n[c] / (n[c] + TRUST), used.get(c, (0, 10))[1]
        out["offset"][c] = k * (at(c, a) - new(c, a)) + (1 - k) * hist
    return out
