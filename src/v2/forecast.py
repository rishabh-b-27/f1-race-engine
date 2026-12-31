"""
Forecast targets, features and the gradient-boosted forecaster.

Targets, per driver-lap:
  PositionTarget10  class 10 laps ahead, as in v1: P1..P8, 9 = P9+, 10 = DNF
  FinishTarget      final result: 1..19 = finishing place, 20 = P20 or lower, 21 = did not finish
  PitSoon           the driver stops within the next three laps
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features.target import add_position_target

HORIZON = 10
CLASSES = list(range(1, 11))
FINISH_CLASSES = 21
PLACES = FINISH_CLASSES - 1      # the last place class also holds P21 and P22 in a 22-car field
STATES = ("GREEN", "YELLOW", "SC", "VSC", "RED")
COMPOUND_COLS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
STREET = {"Monaco", "Marina Bay", "Singapore", "Baku", "Jeddah", "Las Vegas", "Miami", "Melbourne", "Madrid"}

FEATURES = [
    # race situation
    "Position", "GapToLeader", "GapToAhead", "GapToBehind", "LapsRemaining", "RaceProgress", "Grid",
    "PositionChange5", "CarsRunning", "Street",
    # tyres
    "TyreLife", "StopsDone", "RuleSatisfied", "ProjectedDegLoss10", "FreshDelta", "PitIn", "PitOut",
    "AgeVsAhead", "AgeVsBehind", *[f"Tyre_{c}" for c in COMPOUND_COLS],
    # pace, live and learned
    "DriverPace", "TeammatePaceGap", "RecentPace", "PaceVsAhead", "PaceVsBehind",
    "QualiGap", "CarRating", "SkillRating", "RatingSd",
    # weather and race state
    "AirTemp", "TrackTemp", "Humidity", "WindSpeed", "Rainfall", "RainShare5", "TrackTempTrend5",
    "FieldWetShare", "OnWetTyre", *[f"State_{s}" for s in STATES], "LapsSinceSC",
]


def features(frame, drivers, params, rating, quali, event):
    """Model inputs per driver-lap. Every value is known when that lap ends."""
    f = frame.sort_values(["LapNumber", "Position"]).reset_index(drop=True)
    f["Grid"] = f["Driver"].map(dict(zip(drivers["Driver"], drivers["Grid"]))).fillna(20)
    f["RaceProgress"] = f["LapNumber"] / f["TotalLaps"]
    f["CarsRunning"] = f.groupby("LapNumber")["Driver"].transform("size")
    f["Street"] = float(event["location"] in STREET)
    f["PositionChange5"] = f["Position"] - f.groupby("Driver")["Position"].shift(5)

    # Terms from the pace model as it stood at that same lap.
    teams = dict(zip(drivers["Driver"], drivers["Team"]))
    mate = {d: next((e for e, t in teams.items() if t == teams[d] and e != d), None) for d in teams}
    pace, proj, fresh, mates = [], [], [], []
    for lap, d, c, age in zip(f["LapNumber"], f["Driver"], f["Compound"], f["TyreLife"].fillna(1)):
        p = params.get(int(lap))
        if p is None:
            pace.append(np.nan); proj.append(np.nan); fresh.append(np.nan); mates.append(np.nan)
            continue
        dp = p["driver"].get(d, 0.0)
        c = "MEDIUM" if c == "UNKNOWN" else c
        k, q = p["deg"][c], p["quad"][c]
        pace.append(dp)
        mates.append(dp - p["driver"].get(mate.get(d), dp))
        proj.append(sum(k * i + q * ((age + i) ** 2 - age ** 2) for i in range(1, HORIZON + 1)))
        fresh.append(k * age + q * age ** 2)
    f["DriverPace"], f["TeammatePaceGap"], f["ProjectedDegLoss10"], f["FreshDelta"] = pace, mates, proj, fresh

    # Last five clean laps against the field's median on the same laps.
    med = f[f["Clean"]].groupby("LapNumber")["LapTimeS"].median()
    delta = (f["LapTimeS"] - f["LapNumber"].map(med)).where(f["Clean"])
    f["RecentPace"] = delta.groupby(f["Driver"]).transform(lambda s: s.rolling(5, min_periods=1).mean())

    # Against the cars directly ahead and behind.
    lap = f.groupby("LapNumber")
    f["AgeVsAhead"] = f["TyreLife"] - lap["TyreLife"].shift(1)
    f["AgeVsBehind"] = f["TyreLife"] - lap["TyreLife"].shift(-1)
    f["PaceVsAhead"] = f["DriverPace"] - lap["DriverPace"].shift(1)
    f["PaceVsBehind"] = f["DriverPace"] - lap["DriverPace"].shift(-1)

    f["QualiGap"] = f["Driver"].map(quali).clip(upper=6)
    for col, key in (("CarRating", "car"), ("SkillRating", "skill"), ("RatingSd", "sd")):
        f[col] = f["Driver"].map({d: r[key] for d, r in rating.items()})

    for c in COMPOUND_COLS:
        f[f"Tyre_{c}"] = f["Compound"] == c
    for s in STATES:
        f[f"State_{s}"] = f["RaceState"] == s
    state = f.groupby("LapNumber")["RaceState"].first().sort_index()
    since, n = {}, 30
    for l, s in state.items():
        n = 0 if s in ("SC", "VSC", "RED") else min(n + 1, 30)
        since[l] = n
    f["LapsSinceSC"] = f["LapNumber"].map(since)
    f[FEATURES] = f[FEATURES].astype(float)
    return f


class _Session:
    """Adapter so v1's target builder can read v2 driver results."""

    def __init__(self, drivers):
        self.results = pd.DataFrame({"Abbreviation": drivers["Driver"], "Status": drivers["Status"]})


def with_target(feat, drivers):
    out = add_position_target(feat, _Session(drivers), horizon=HORIZON, top_n=8)
    # Only laps whose +10 lap exists: otherwise late laps would be labelled for retirements alone.
    final = out["FinalLap"] if "FinalLap" in out else out["TotalLaps"]
    out.loc[out["LapNumber"] + HORIZON > final, "PositionTarget10"] = np.nan

    last = out.sort_values("LapNumber").groupby("Driver")["Position"].last()
    result = {}
    for d in drivers.itertuples():
        if d.Status == "Retired":
            result[d.Driver] = FINISH_CLASSES
        else:  # disqualified cars keep the place they held on track
            result[d.Driver] = np.minimum(d.Finish if pd.notna(d.Finish) else last.get(d.Driver, np.nan), PLACES)
    out["FinishTarget"] = out["Driver"].map(result)

    out = out.sort_values(["Driver", "LapNumber"])
    stop = out.groupby("Driver")["PitIn"]
    out["PitSoon"] = np.max([stop.shift(-i).fillna(0).to_numpy(float) for i in (1, 2, 3)], axis=0)
    return out.sort_values(["LapNumber", "Position"]).reset_index(drop=True)


# ---------------------------------------------------------------- gradient boosting

GBM = dict(objective="multiclass", learning_rate=0.04, num_leaves=15, min_child_samples=150,
           subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=10.0, verbosity=-1, seed=7, num_threads=1)
ROUNDS = 220


def fit_gbm(train, target="PositionTarget10", classes=len(CLASSES), rounds=ROUNDS):
    t = train[train[target].notna()]
    data = lgb.Dataset(t[FEATURES], t[target].astype(int) - 1)
    return lgb.train({**GBM, "num_class": classes}, data, num_boost_round=rounds)


def persistence_table(train):
    """How often each class turns into each other class 10 laps later."""
    t = train[train["PositionTarget10"].notna()]
    cur, y = current_class(t), t["PositionTarget10"].astype(int).to_numpy()
    table = np.ones((10, 10))
    np.add.at(table, (cur - 1, y - 1), 1)
    return table / table.sum(axis=1, keepdims=True)


def current_class(X):
    return X["Position"].fillna(20).clip(upper=9).astype(int).to_numpy()
