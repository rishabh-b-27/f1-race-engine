"""
Position forecast v2: probability of each driver's position 10 laps ahead
(P1 to P8 individually, P9 or lower, or DNF), as in v1, with weather,
live pace and tyre-state features added.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss

from src.features.target import add_position_target

CLASSES = list(range(1, 11))
HORIZON = 10
STATES = ("GREEN", "YELLOW", "SC", "VSC", "RED")
COMPOUND_COLS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")

FEATURES = [
    "Position", "GapToLeader", "GapToAhead", "GapToBehind", "LapsRemaining", "RaceProgress",
    "TyreLife", "StopsDone", "RuleSatisfied", "Grid", "DriverPace", "TeammatePaceGap",
    "ProjectedDegLoss10", "AirTemp", "TrackTemp", "Humidity", "WindSpeed", "Rainfall",
    "RainShare5", "TrackTempTrend5", "FieldWetShare", "OnWetTyre", "Elo",
    *[f"Tyre_{c}" for c in COMPOUND_COLS], *[f"State_{s}" for s in STATES],
]


def features(frame, drivers, params, elo):
    """Model inputs per driver-lap. Pace terms come from the fit at that same lap."""
    f = frame.copy()
    grid = dict(zip(drivers["Driver"], drivers["Grid"]))
    f["Grid"] = f["Driver"].map(grid)
    f["RaceProgress"] = f["LapNumber"] / f["TotalLaps"]
    pace, mate, proj = [], [], []
    teams = dict(zip(drivers["Driver"], drivers["Team"]))
    for _, r in f.iterrows():
        p = params.get(int(r["LapNumber"]))
        if p is None:
            pace.append(np.nan); mate.append(np.nan); proj.append(np.nan)
            continue
        dp = p["driver"].get(r["Driver"], 0.0)
        pace.append(dp)
        mates = [p["driver"].get(d, 0.0) for d, t in teams.items() if t == teams.get(r["Driver"]) and d != r["Driver"]]
        mate.append(dp - mates[0] if mates else 0.0)
        age = r["TyreLife"] if pd.notna(r["TyreLife"]) else 1
        c = r["Compound"]
        k, q = p["deg"].get(c, 0.0), p["quad"].get(c, 0.0)
        proj.append(sum(k * (age + i) + q * (age + i) ** 2 for i in range(1, HORIZON + 1)) - HORIZON * (k * age + q * age ** 2))
    f["DriverPace"], f["TeammatePaceGap"], f["ProjectedDegLoss10"] = pace, mate, proj
    f["Elo"] = f["Driver"].map(elo).fillna(np.nanmedian(list(elo.values())) if elo else 1700)
    for c in COMPOUND_COLS:
        f[f"Tyre_{c}"] = (f["Compound"] == c).astype(int)
    for s in STATES:
        f[f"State_{s}"] = (f["RaceState"] == s).astype(int)
    for c in ("Rainfall", "RuleSatisfied", "OnWetTyre"):
        f[c] = f[c].astype(float)
    return f


class _Session:
    """Adapter so v1's target builder can read v2 driver results."""

    def __init__(self, drivers):
        self.results = pd.DataFrame({"Abbreviation": drivers["Driver"], "Status": drivers["Status"]})


def with_target(feat, drivers):
    out = add_position_target(feat, _Session(drivers), horizon=HORIZON, top_n=8)
    return out


def model():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, random_state=42,
    )


def _proba(m, X):
    p = np.full((len(X), len(CLASSES)), 1e-6)
    raw = m.predict_proba(X)
    for j, c in enumerate(m.classes_):
        p[:, CLASSES.index(int(c))] = raw[:, j]
    return p / p.sum(axis=1, keepdims=True)


def persistence(X):
    """Baseline: the driver keeps the current position class, with fixed spread learnt from training."""
    pos = X["Position"].fillna(20).clip(upper=9).astype(int).to_numpy()
    return pos


def fit_persistence(train):
    """How often the class 10 laps later equals the current class, per current class."""
    cur = persistence(train)
    y = train["PositionTarget10"].astype(int).to_numpy()
    table = np.full((10, 10), 1.0)
    for a, b in zip(cur, y):
        table[a - 1, b - 1] += 1
    return table / table.sum(axis=1, keepdims=True)


def evaluate(datasets):
    """Chronological validation: each race is predicted by a model trained only on earlier races."""
    rows = []
    for k in range(2, len(datasets)):
        train = pd.concat([d for _, d in datasets[:k]], ignore_index=True)
        name, test = datasets[k]
        m = model().fit(train[FEATURES], train["PositionTarget10"].astype(int))
        p = _proba(m, test[FEATURES])
        y = test["PositionTarget10"].astype(int).to_numpy()
        base = fit_persistence(train)[persistence(test) - 1]
        rows.append(
            {
                "race": name,
                "trainRaces": k,
                "samples": int(len(test)),
                "logLoss": float(log_loss(y, p, labels=CLASSES)),
                "accuracy": float(accuracy_score(y, np.array(CLASSES)[p.argmax(1)])),
                "baselineLogLoss": float(log_loss(y, base, labels=CLASSES)),
                "baselineAccuracy": float(accuracy_score(y, np.array(CLASSES)[base.argmax(1)])),
                "within1": float(np.mean(np.abs(np.array(CLASSES)[p.argmax(1)] - y) <= 1)),
            }
        )
    return rows


def leave_one_out(datasets):
    """Forecasts for display: each race predicted by a model trained on every other race."""
    out = {}
    for k, (name, test) in enumerate(datasets):
        train = pd.concat([d for j, (_, d) in enumerate(datasets) if j != k], ignore_index=True)
        m = model().fit(train[FEATURES], train["PositionTarget10"].astype(int))
        out[name] = _proba(m, test[FEATURES])
    return out


def predict_all(m, feat):
    return _proba(m, feat[FEATURES])


def importance(datasets, sample=4000, seed=0):
    """Permutation importance of the full-season model on a held-out race sample."""
    from sklearn.inspection import permutation_importance

    train = pd.concat([d for _, d in datasets[:-3]], ignore_index=True)
    test = pd.concat([d for _, d in datasets[-3:]], ignore_index=True)
    test = test.sample(min(sample, len(test)), random_state=seed)
    m = model().fit(train[FEATURES], train["PositionTarget10"].astype(int))
    r = permutation_importance(m, test[FEATURES], test["PositionTarget10"].astype(int), scoring="neg_log_loss", n_repeats=3, random_state=seed)
    pairs = sorted(zip(FEATURES, r.importances_mean), key=lambda x: -x[1])
    return [{"feature": a, "importance": float(b)} for a, b in pairs]
