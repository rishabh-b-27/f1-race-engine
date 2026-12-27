"""
Lap-time model refitted at every lap of a race, using only laps up to that lap.

    lap time = base + driver pace + compound offset
               + degradation x tyre age + curvature x tyre age^2
               + lap slope x lap number              (fuel burn and track evolution)
               + slick penalty x field wet share     (slicks on a wet track)
               + wet-tyre penalty x (1 - wet share)  (intermediates on a drying track)

The fit is a ridge regression pulled toward season priors, so a compound that
nobody has run yet in this race starts from what earlier races showed and moves
toward this race's data as laps arrive.
"""

import numpy as np
import pandas as pd

COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")

GENERIC_PRIOR = {
    "offset": {"SOFT": 0.0, "MEDIUM": 0.35, "HARD": 0.7, "INTERMEDIATE": 2.0, "WET": 5.0},
    "deg": {"SOFT": 0.09, "MEDIUM": 0.055, "HARD": 0.035, "INTERMEDIATE": 0.05, "WET": 0.04},
    "quad": {c: 0.0 for c in COMPOUNDS},
    "lapSlope": -0.05,
    "slickWet": 12.0,
    "wetDry": 6.0,
    "pitLoss": 22.0,
}

# Prior strength in "equivalent laps" of data for each parameter group.
STRENGTH = {"driver": 3.0, "offset": 25.0, "deg": 40.0, "quad": 300.0, "lapSlope": 40.0, "wet": 20.0}

MIN_CLEAN_LAPS = 25
PRIOR_WINDOW = 24  # races a season prior remembers


def _design(laps, drivers):
    n = len(laps)
    cols, names, groups = [], [], []
    cols.append(np.ones(n)); names.append("base"); groups.append(None)
    for d in drivers:
        cols.append((laps["Driver"] == d).to_numpy(float)); names.append(("driver", d)); groups.append("driver")
    age = laps["TyreLife"].fillna(1).to_numpy(float)
    compound = laps["Compound"].replace("UNKNOWN", "MEDIUM")  # feed outages: assume the middle tyre
    for c in COMPOUNDS:
        on = (compound == c).to_numpy(float)
        if c != "SOFT":
            cols.append(on); names.append(("offset", c)); groups.append("offset")
        cols.append(on * age); names.append(("deg", c)); groups.append("deg")
        cols.append(on * age ** 2); names.append(("quad", c)); groups.append("quad")
    cols.append(laps["LapNumber"].to_numpy(float)); names.append("lapSlope"); groups.append("lapSlope")
    wet = laps["FieldWetShare"].fillna(0).to_numpy(float)
    slick = (~laps["Compound"].isin(["INTERMEDIATE", "WET"])).to_numpy(float)
    cols.append(slick * wet); names.append("slickWet"); groups.append("wet")
    cols.append((1 - slick) * (1 - wet)); names.append("wetDry"); groups.append("wet")
    return np.column_stack(cols), names, groups


def _prior_value(name, prior):
    if name == "base" or name[0] == "driver":
        return 0.0
    if isinstance(name, tuple):
        return prior[name[0]][name[1]]
    return prior[name]


def fit(laps, drivers, prior):
    """Ridge fit on clean laps. Returns a params dict or None if too little data."""
    data = laps[laps["Clean"]]
    if len(data) < MIN_CLEAN_LAPS:
        return None
    X, names, groups = _design(data, drivers)
    y = data["LapTimeS"].to_numpy(float)
    n = len(y)
    scale = (X ** 2).sum(axis=0) / n
    lam = np.array([0.0 if g is None else STRENGTH[g] * max(s, 1e-9) for g, s in zip(groups, scale)])
    beta0 = np.array([_prior_value(nm, prior) for nm in names])
    beta0[0] = float(np.median(y))
    A = X.T @ X + np.diag(lam)
    b = X.T @ y + lam * beta0
    beta = np.linalg.solve(A, b)
    resid = y - X @ beta
    sigma = float(1.4826 * np.median(np.abs(resid - np.median(resid))))

    p = {"base": float(beta[0]), "driver": {}, "offset": {"SOFT": 0.0}, "deg": {}, "quad": {}}
    for nm, v in zip(names[1:], beta[1:]):
        if isinstance(nm, tuple):
            p[nm[0]][nm[1]] = float(v)
        else:
            p[nm] = float(v)
    # Express driver pace relative to the field average so base is a field lap.
    mean = float(np.mean(list(p["driver"].values()))) if p["driver"] else 0.0
    p["base"] += mean
    p["driver"] = {d: v - mean for d, v in p["driver"].items()}
    p["sigma"] = max(sigma, 0.15)
    p["cleanLaps"] = int(n)
    return p


def predict(p, driver, compound, age, lap, wet_share=0.0):
    compound = "MEDIUM" if compound == "UNKNOWN" else compound
    slick = compound not in ("INTERMEDIATE", "WET")
    return (
        p["base"]
        + p["driver"].get(driver, 0.0)
        + p["offset"].get(compound, 0.0)
        + p["deg"].get(compound, 0.0) * age
        + p["quad"].get(compound, 0.0) * age ** 2
        + p["lapSlope"] * lap
        + (p["slickWet"] * wet_share if slick else p["wetDry"] * (1 - wet_share))
    )


def green_stops(frame):
    """In-lap and out-lap pairs run entirely under green, one row per stop."""
    g = frame.sort_values(["Driver", "LapNumber"])
    nxt = g.groupby("Driver")[["LapNumber", "LapTimeS", "Compound", "FieldWetShare", "RaceState"]].shift(-1).add_suffix("Out")
    s = pd.concat([g, nxt], axis=1)
    s = s[s["PitIn"] & (s["RaceState"] == "GREEN") & (s["RaceStateOut"] == "GREEN")]
    return s.dropna(subset=["LapTimeS", "LapTimeSOut"])


def pit_loss(stops, p, upto, prior_loss):
    """Green-flag pit loss: in-lap plus out-lap against two predicted clean laps."""
    losses = []
    for s in stops[stops["LapNumberOut"] <= upto].itertuples():
        expect = predict(p, s.Driver, s.Compound, s.TyreLife or 1, s.LapNumber, s.FieldWetShare or 0) + predict(
            p, s.Driver, s.CompoundOut, 1, s.LapNumberOut, s.FieldWetShareOut or 0
        )
        loss = s.LapTimeS + s.LapTimeSOut - expect
        if 8 < loss < 60:
            losses.append(loss)
    k = 3.0
    return float((sum(losses) + k * prior_loss) / (len(losses) + k)), len(losses)


def checkpoints(frame, prior):
    """Params at every lap, each fitted only on laps up to and including that lap."""
    drivers = sorted(frame["Driver"].unique())
    clean = frame[frame["Clean"]]
    stops = green_stops(frame)
    out = {}
    for lap in range(1, int(frame["LapNumber"].max()) + 1):
        p = fit(clean[clean["LapNumber"] <= lap], drivers, prior)
        if p is None:
            continue
        p["pitLoss"], p["pitSamples"] = pit_loss(stops, p, lap, prior["pitLoss"])
        out[lap] = p
    return out


def update_prior(prior, final_params_list):
    """Season prior: average of finished races' end-of-race fits, blended with the generic prior."""
    if not final_params_list:
        return prior
    new = {"offset": {}, "deg": {}, "quad": {}}
    final_params_list = final_params_list[-PRIOR_WINDOW:]
    w = len(final_params_list)
    blend = lambda g, v: (sum(v) + 2 * g) / (w + 2)
    for group in ("offset", "deg", "quad"):
        for c in COMPOUNDS:
            vals = [p[group].get(c, GENERIC_PRIOR[group][c]) for p in final_params_list]
            new[group][c] = blend(GENERIC_PRIOR[group][c], vals)
    for key in ("lapSlope", "slickWet", "wetDry", "pitLoss"):
        new[key] = blend(GENERIC_PRIOR[key], [p[key] for p in final_params_list])
    return new
