"""
Eight driver skills measured from 2022-25 lap data, then grouped with k-means.

Cars differ far more than drivers, so nearly every skill is measured in a way that cancels
the car: against the team mate in the same race, or against what a model expected given
the cars involved. Each skill has one value per driver per race. That allows an
honest check: split the races in two halves and see whether the halves agree.
Skills that do not repeat are shown on the cards but kept out of the clustering.
"""

import numpy as np
import pandas as pd

from src.v2 import behaviour
from src.v2.pace_model import predict

SKILLS = {
    "pace": ("Pace", "Race pace against the team mate, linked across teams"),
    "quali": ("Qualifying", "Qualifying gap to the team mate, linked across teams"),
    "rain": ("Rain", "Pace on wet-weather tyres against the team mate, linked across teams"),
    "starts": ("Starts", "Places gained on lap 1 against the average for that grid slot"),
    "attack": ("Overtaking", "Passes made against what the pass model expected"),
    "defence": ("Defending", "Places kept against what the pass model expected"),
    "tyres": ("Tyre care", "Pace lost per lap of tyre age, against other cars on the same tyre"),
    "steady": ("Consistency", "How little lap times scatter around the pace model"),
}


def lap_residuals(r):
    """Clean laps against the race's final pace model, in % of a lap. Includes the driver's own offset."""
    f, params = r["frame"], r["params"]
    if not params:
        return None
    p = params[max(params)]
    d = f[f["Clean"]].copy()
    fit = np.array([predict(p, a, c, t or 1, l, w) for a, c, t, l, w in
                    zip(d["Driver"], d["Compound"], d["TyreLife"].fillna(1), d["LapNumber"], d["FieldWetShare"])])
    d["res"] = 100 * (d["LapTimeS"].to_numpy(float) - fit) / p["base"]
    # Shared error on a lap (track evolution, a drying line) says nothing about one driver.
    d["res"] -= d.groupby("LapNumber")["res"].transform("median")
    return d


def wet_gap(r):
    """Pace on wet-weather tyres per driver, % off the field's median on the same laps."""
    f = r["frame"]
    d = f[(f["FieldWetShare"] > 0.7) & f["Compound"].isin(["INTERMEDIATE", "WET"]) & (f["RaceState"] == "GREEN")
          & ~f["PitIn"] & ~f["PitOut"] & (f["LapNumber"] > 2) & f["LapTimeS"].notna()].copy()
    med = d.groupby("LapNumber")["LapTimeS"].transform("median")
    d["g"] = 100 * (d["LapTimeS"] / med - 1)
    d = d[d["g"].abs() < 5]
    g = d.groupby("Driver")["g"].agg(["median", "size"])
    return g[g["size"] >= 8]["median"].to_dict()


def passes(r, model):
    """Every lap a car spent within two seconds behind another, with the model's odds of a pass."""
    f, params = r["frame"], r["params"]
    laps = {l: g.set_index("Driver") for l, g in f[f["Position"].notna()].groupby("LapNumber")}
    last = f.groupby("Driver")["LapNumber"].max()
    out = []
    for lap, a in laps.items():
        b, p = laps.get(lap + 1), params.get(int(lap))
        if b is None or p is None or lap < 3 or a["RaceState"].iat[0] != "GREEN" or b["RaceState"].iat[0] != "GREEN":
            continue
        order = a.sort_values("Position").index
        for i, j in zip(order[:-1], order[1:]):
            if i not in b.index or j not in b.index or a.at[i, "PitIn"] or a.at[j, "PitIn"] or b.at[i, "PitIn"] or b.at[j, "PitIn"]:
                continue
            gap = a.at[j, "T"] - a.at[i, "T"]
            if not 0 <= gap < 2:
                continue
            ti, tj = (predict(p, d, b.at[d, "Compound"], b.at[d, "TyreLife"], lap + 1, b.at[d, "FieldWetShare"]) for d in (i, j))
            slow = b.at[i, "LapTimeS"] - ti           # a car in trouble is not a fair pass
            out.append({"lap": int(lap) + 1, "ahead": i, "behind": j, "gap": gap, "delta": ti - tj, "ok": int(b.at[j, "Position"] < b.at[i, "Position"]),
                        "slow": float(slow), "trouble": bool(not slow < 2.5 or last[i] < lap + 4), "wet": float(b.at[i, "FieldWetShare"]), "pos": int(b.at[j, "Position"])})
    d = pd.DataFrame(out)
    if len(d):
        d["p"] = model.proba(r["event"]["circuit"], d["delta"].to_numpy(), d["gap"].to_numpy())
    return d


def linked(rows, ridge=2.0):
    """
    rows: (race, driver, team, value). Splits value into race + car(team, year) + driver.
    Drivers who changed teams link the cars. Returns the driver part.
    """
    d = pd.DataFrame(rows, columns=["race", "driver", "car", "v"])
    d["v"] -= d.groupby("race")["v"].transform("median")
    d["v"] = d["v"].clip(-3, 3)
    ds, cs = sorted(d["driver"].unique()), sorted(d["car"].unique())
    X = np.zeros((len(d), len(ds) + len(cs)))
    X[np.arange(len(d)), d["driver"].map({k: i for i, k in enumerate(ds)})] = 1
    X[np.arange(len(d)), len(ds) + d["car"].map({k: i for i, k in enumerate(cs)})] = 1
    pen = np.diag([ridge] * len(ds) + [0.2] * len(cs))
    b = np.linalg.solve(X.T @ X + pen, X.T @ d["v"])
    return dict(zip(ds, b[: len(ds)]))


def collect(races, model):
    """Per-race raw ingredients, so any subset of races can be scored."""
    from src.v2.prepare import race_pace
    out = []
    slot = {}
    for r in races:
        first = r["frame"][r["frame"]["LapNumber"] == 1].set_index("Driver")["Position"]
        grid = dict(zip(r["drivers"]["Driver"], r["drivers"]["Grid"]))
        gain = {d: grid[d] - p for d, p in first.items() if grid.get(d) and np.isfinite(grid[d]) and np.isfinite(p)}
        for d, g in gain.items():
            slot.setdefault(int(grid[d]), []).append(g)
        out.append({"r": r, "grid": grid, "gain": gain, "team": {d: f"{t}{r['event']['year']}" for d, t in zip(r["drivers"]["Driver"], r["drivers"]["Team"])},
                    "pace": race_pace(r["params"], r["frame"]), "wet": wet_gap(r), "pass": passes(r, model), "res": lap_residuals(r)})
    typical = {k: np.mean(v) for k, v in slot.items()}
    for o in out:
        o["start"] = {d: g - typical[int(o["grid"][d])] for d, g in o["gain"].items()}
        dry = o["res"][(o["res"]["FieldWetShare"] == 0)] if o["res"] is not None else None
        o["slope"], o["scatter"] = [], {}
        if dry is not None and len(dry):
            for d, g in dry.groupby("Driver"):
                if len(g) >= 12:
                    o["scatter"][d] = 1.4826 * np.median(np.abs(g["res"] - g["res"].median()))
                for _, s in g.groupby("Stint"):
                    if len(s) >= 8:
                        a = s["TyreLife"].to_numpy(float) - s["TyreLife"].mean()
                        o["slope"].append((d, float((a * (s["res"] - s["res"].mean())).sum()), float((a ** 2).sum())))
        med = np.median(list(o["scatter"].values())) if o["scatter"] else 1
        o["scatter"] = {d: v / med for d, v in o["scatter"].items()}
    return out


def score(items):
    """Skill -> driver -> value, higher is better."""
    s = {}
    neg = lambda x: {d: -v for d, v in x.items()}
    s["pace"] = neg(linked([(i, d, o["team"][d], v) for i, o in enumerate(items) for d, v in o["pace"].items() if d in o["team"]]))
    s["quali"] = neg(linked([(i, d, o["team"][d], v) for i, o in enumerate(items) for d, v in o["r"]["quali"].items() if d in o["team"]]))
    # Rain is pace in the wet, not extra pace in the wet: the extra part does not repeat between races.
    wet = [(i, d, o["team"][d], v) for i, o in enumerate(items) if len(o["wet"]) > 8 for d, v in o["wet"].items()]
    s["rain"] = neg(linked(wet, 3.0)) if wet else {}
    n = {}
    for o in items:
        for d, v in o["start"].items():
            n.setdefault(d, []).append(np.clip(v, -6, 6))
    s["starts"] = {d: sum(v) / (len(v) + 5) for d, v in n.items()}
    P = pd.concat([o["pass"] for o in items if len(o["pass"])])
    P = P[~P["trouble"]]
    for key, who, sign in (("attack", "behind", 1), ("defence", "ahead", -1)):
        g = P.groupby(who).agg(ok=("ok", "sum"), p=("p", "sum"))
        s[key] = {d: sign * np.log((v.ok + 8) / (v.p + 8)) for d, v in g.iterrows()}
    num, den = {}, {}
    for o in items:
        for d, a, b in o["slope"]:
            num[d] = num.get(d, 0) + a; den[d] = den.get(d, 0) + b
    s["tyres"] = {d: -num[d] / (den[d] + 3000) for d in num}
    sc = {}
    for o in items:
        for d, v in o["scatter"].items():
            sc.setdefault(d, []).append(v)
    s["steady"] = {d: -np.median(v) for d, v in sc.items() if len(v) >= 4}
    return s
