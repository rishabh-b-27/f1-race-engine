"""
How teams and drivers actually behave, learned from past seasons and exported
to the browser as plain coefficients so the strategist can use them live.

  PitModel       discrete-time survival model: chance that a car stops on the next lap
  CompoundModel  which dry tyre goes on when it does
  PassModel      chance that a car within two seconds gets past in one lap, with a
                 partially pooled effect for every circuit
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from src.v2.pace_model import predict

DRY = ("SOFT", "MEDIUM", "HARD")
TYPICAL = {"SOFT": 16.0, "MEDIUM": 22.0, "HARD": 30.0, "INTERMEDIATE": 22.0, "WET": 14.0, "UNKNOWN": 22.0}


# ---------------------------------------------------------------- pit stops

PIT_TERMS = ["bias", "rel", "rel2", "over", "soft", "hard", "softRel", "hardRel", "sc", "vsc", "scRel", "vscRel",
             "need", "needLate", "late", "last8", "early", "stops", "stopsRel", "degLoss", "wetMismatch", "dryMismatch"]


def pit_design(age, compound, lap, total, sc, vsc, need, stops, deg_loss, wet):
    """Inputs describe the lap about to be driven. docs/js/strategist.js mirrors this line for line."""
    typical = np.array([TYPICAL[c] for c in compound])
    rel = np.minimum(age / typical, 2.5)
    soft, hard = (compound == "SOFT") * 1.0, (compound == "HARD") * 1.0
    on_wet = np.isin(compound, ["INTERMEDIATE", "WET"]) * 1.0
    prog, left = lap / total, total - lap
    late = np.clip((prog - 0.6) / 0.4, 0, 1)
    return np.column_stack([
        np.ones(len(age)), rel, rel ** 2, np.maximum(rel - 1, 0), soft, hard, soft * rel, hard * rel, sc, vsc,
        sc * np.minimum(rel, 1), vsc * np.minimum(rel, 1), need, need * late, late, (left <= 8) * 1.0, (lap <= 6) * 1.0,
        np.minimum(stops, 3), np.minimum(stops, 3) * rel, np.clip(deg_loss, -1, 4), (1 - on_wet) * wet, on_wet * (1 - wet)])


def pit_rows(race):
    f, params = race["frame"], race["params"]
    g = f.sort_values(["Driver", "LapNumber"])
    nxt = g.groupby("Driver")[["PitIn", "RaceState"]].shift(-1)
    g = g.assign(StopNext=nxt["PitIn"], StateNext=nxt["RaceState"])
    g = g[g["StopNext"].notna() & (g["RaceState"] != "RED") & (g["StateNext"] != "RED") & g["TyreLife"].notna() & ~g["PitIn"]]
    deg = []
    for lap, c, age in zip(g["LapNumber"], g["Compound"], g["TyreLife"]):
        p, c = params.get(int(lap)), "MEDIUM" if c == "UNKNOWN" else c
        deg.append(0.0 if p is None else p["deg"][c] * age + p["quad"][c] * age ** 2)
    X = pit_design(g["TyreLife"].to_numpy(float), g["Compound"].to_numpy(str), g["LapNumber"].to_numpy(float) + 1,
                   g["TotalLaps"].to_numpy(float), (g["StateNext"] == "SC").to_numpy(float), (g["StateNext"] == "VSC").to_numpy(float),
                   (~g["RuleSatisfied"]).to_numpy(float), g["StopsDone"].to_numpy(float), np.array(deg), g["FieldWetShare"].to_numpy(float))
    return X, g["StopNext"].astype(int).to_numpy()


def fit_pit(races):
    X, y = map(np.concatenate, zip(*(pit_rows(r) for r in races)))
    m = LogisticRegression(C=1.0, fit_intercept=False, max_iter=3000).fit(X, y)
    return m


# ---------------------------------------------------------------- tyre choice

CHOICE_TERMS = ["bias", "wasSoft", "wasHard", "need", "left", "left2", "needSoft", "needHard"]


def choice_design(compound, need, left):
    s, h = (compound == "SOFT") * 1.0, (compound == "HARD") * 1.0
    return np.column_stack([np.ones(len(left)), s, h, need, left, left ** 2, need * s, need * h])


def fit_choice(races):
    X, y = [], []
    for r in races:
        g = r["frame"].sort_values(["Driver", "LapNumber"])
        to = g.groupby("Driver")["Compound"].shift(-1)
        k = g["PitIn"] & g["Compound"].isin(DRY) & to.isin(DRY)
        g, to = g[k], to[k]
        X.append(choice_design(g["Compound"].to_numpy(str), (~g["RuleSatisfied"]).to_numpy(float),
                               (g["LapsRemaining"] / g["TotalLaps"]).to_numpy(float)))
        y.append(to.to_numpy(str))
    return LogisticRegression(C=1.0, fit_intercept=False, max_iter=3000).fit(np.concatenate(X), np.concatenate(y))


# ---------------------------------------------------------------- overtaking

PASS_TERMS = ["bias", "delta", "deltaPos", "gap", "close", "closeDelta"]


def pass_design(delta, gap):
    """delta: seconds per lap the chasing car is faster. gap: seconds behind at the line."""
    d = np.clip(delta, -2, 3)
    close = (gap < 1.0) * 1.0
    return np.column_stack([np.ones(len(d)), d, np.maximum(d, 0), gap, close, close * d])


def pass_rows(race):
    f, params = race["frame"], race["params"]
    laps = {l: g.set_index("Driver") for l, g in f[f["Position"].notna()].groupby("LapNumber")}
    D, G, y = [], [], []
    for lap, a in laps.items():
        b, p = laps.get(lap + 1), params.get(int(lap))
        if b is None or p is None or lap < 3 or a["RaceState"].iat[0] != "GREEN" or b["RaceState"].iat[0] != "GREEN":
            continue
        order = a.sort_values("Position").index
        for i, j in zip(order[:-1], order[1:]):
            if i not in b.index or j not in b.index:
                continue
            if a.at[i, "PitIn"] or a.at[j, "PitIn"] or b.at[i, "PitIn"] or b.at[j, "PitIn"]:
                continue
            gap = a.at[j, "T"] - a.at[i, "T"]
            if not 0 <= gap < 2:
                continue
            ti, tj = (predict(p, d, b.at[d, "Compound"], b.at[d, "TyreLife"], lap + 1, b.at[d, "FieldWetShare"]) for d in (i, j))
            D.append(ti - tj); G.append(gap); y.append(int(b.at[j, "Position"] < b.at[i, "Position"]))
    return np.array(D, float), np.array(G, float), np.array(y, int)


class PassModel:
    """Logistic regression whose circuit effects are shrunk toward the all-circuit average."""

    def fit(self, races):
        rows = [(r["event"]["circuit"], *pass_rows(r)) for r in races]
        self.circuits = sorted({r[0] for r in rows})
        X = np.concatenate([self._design(c, D, G) for c, D, G, _ in rows])
        y = np.concatenate([r[3] for r in rows])
        # Penalised by scaling: circuit columns at 0.5 keep their effects smaller than shared terms.
        self.m = LogisticRegression(C=1.0, fit_intercept=False, max_iter=3000).fit(X, y)
        return self

    def _design(self, circuit, D, G):
        C = np.zeros((len(D), len(self.circuits)))
        if circuit in self.circuits:
            C[:, self.circuits.index(circuit)] = 0.5
        return np.column_stack([pass_design(D, G), C])

    def proba(self, circuit, D, G):
        return self.m.predict_proba(self._design(circuit, D, G))[:, 1]

    def export(self):
        w, k = self.m.coef_[0], len(PASS_TERMS)
        return {"terms": dict(zip(PASS_TERMS, w[:k].round(4).tolist())),
                "circuits": dict(zip(self.circuits, (0.5 * w[k:]).round(4).tolist()))}


# ---------------------------------------------------------------- scoring and export

def _score(y, p, base):
    return {"n": int(len(y)), "events": int(y.sum()), "auc": float(roc_auc_score(y, p)),
            "logLoss": float(log_loss(y, p)), "baseLogLoss": float(log_loss(y, np.full(len(y), base)))}


def fit_all(train, test):
    """Fit on past seasons, score on the test season."""
    pit, choice, passing = fit_pit(train), fit_choice(train), PassModel().fit(train)
    Xt, yt = map(np.concatenate, zip(*(pit_rows(r) for r in test)))
    base = np.concatenate([pit_rows(r)[1] for r in train]).mean()
    scores = {"pit": _score(yt, pit.predict_proba(Xt)[:, 1], base)}
    rows = [(r["event"]["circuit"], *pass_rows(r)) for r in test]
    yp = np.concatenate([r[3] for r in rows])
    pp = np.concatenate([passing.proba(c, D, G) for c, D, G, _ in rows])
    pbase = np.concatenate([pass_rows(r)[2] for r in train]).mean()
    scores["pass"] = _score(yp, pp, pbase)
    order = ["SOFT", "MEDIUM", "HARD"]
    coef = {c: choice.coef_[list(choice.classes_).index(c)].round(4).tolist() for c in order}
    export = {"pit": dict(zip(PIT_TERMS, pit.coef_[0].round(4).tolist())), "typical": TYPICAL,
              "choice": coef, "pass": passing.export(), "scores": scores}
    return export
