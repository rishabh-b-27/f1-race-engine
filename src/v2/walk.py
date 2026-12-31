"""
Walk forward through every season, one race at a time.

2022 onward  At the start of a season the networks are trained from scratch on every
             earlier season. Each race is then forecast before the models have seen it,
             and learned from afterwards.
2021         There is nothing earlier to learn from, so its races are split into four
             groups and each group is forecast by models trained on the other three.

    python -m src.v2.walk                  # every season, two at a time
    python -m src.v2.walk --years 2026     # one season

Writes data/processed/walk-YEAR.pkl with every forecast.
"""

import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from src.v2 import forecast as fc, race_net as rn
from src.v2.prepare import CACHE, SEASONS

SEEDS = 3
ONLINE = dict(epochs=2, lr=5e-4)
MEMORY = 24        # races over which online training forgets
GBM_EVERY = 3      # refit boosting every few races
FOLDS = 4


def walk_file(year):
    return CACHE.with_name(f"walk-{year}.pkl")


def load_walk():
    """(year, round) -> forecasts."""
    return {(w["year"], w["round"]): w for y in SEASONS for w in pickle.load(walk_file(y).open("rb"))}


def fill(m, X, classes):
    return np.clip(m.predict(X), 1e-6, 1).reshape(len(X), classes)


def v1_forecasts(races):
    """v1 as it was: calibrated random forest, trained on earlier races of the same season only."""
    from src.data.model_dataset import build_model_dataset
    from src.models.calibrated import create_calibrated_model
    from src.v2.load import load_race

    out, sets = [], []
    for r in races:
        X, y = build_model_dataset(load_race(r["event"]))
        frame = X[["LapNumber"]].copy()
        dcols = [c for c in X if c.startswith("Driver_")]
        frame["Driver"] = X[dcols].idxmax(axis=1).str.removeprefix("Driver_")
        if len(sets) >= 2:
            Xtr = pd.concat([s[0] for s in sets], ignore_index=True).fillna(0)
            ytr = pd.concat([s[1] for s in sets], ignore_index=True)
            m = create_calibrated_model().fit(Xtr, ytr)
            raw = m.predict_proba(X.reindex(columns=Xtr.columns, fill_value=0).fillna(0))
            p = np.full((len(X), 10), 1e-6)
            p[:, m.classes_.astype(int) - 1] = np.clip(raw, 1e-6, 1)
            frame[list(range(10))] = p / p.sum(1, keepdims=True)
            out.append(frame)
        else:
            out.append(None)
        sets.append((X, y))
    return out


def pretrain(items):
    nets = []
    for s in range(SEEDS):
        torch.manual_seed(s)
        nets.append(rn.train(rn.RaceNet(), items, 20, 3e-3, seed=s))
    return nets


def boost(seen):
    return fc.fit_gbm(seen, rounds=120), fc.fit_gbm(seen, "FinishTarget", fc.FINISH_CLASSES, rounds=60)


def record(race, nets, frozen, item, gbms, seen):
    d = race["data"]
    X = d[fc.FEATURES]
    rec = {"year": race["event"]["year"], "round": race["event"]["round"], "name": race["event"]["name"]}
    rec["net10"], rec["netfin"], rec["netpit"] = rn.predict(nets, item)
    rec["frozen10"] = rn.predict(frozen, item)[0]
    rec["gbm10"], rec["gbmfin"] = fill(gbms[0], X, 10), fill(gbms[1], X, fc.FINISH_CLASSES)
    rec["persist10"] = fc.persistence_table(seen)[fc.current_class(d) - 1]
    return rec


def stack(races):
    return pd.concat([r["data"] for r in races], ignore_index=True)


def cross_fit(races):
    """The first season: every race is forecast by models trained on other races of that season."""
    out = [None] * len(races)
    for f in range(FOLDS):
        train = [r for i, r in enumerate(races) if i % FOLDS != f]
        scaler = rn.Scaler([r["data"] for r in train])
        nets, seen = pretrain([rn.tensors(r["data"], scaler) for r in train]), stack(train)
        gbms = boost(seen)
        for i in range(f, len(races), FOLDS):
            out[i] = record(races[i], nets, nets, rn.tensors(races[i]["data"], scaler), gbms, seen)
        print(races[0]["event"]["year"], "group", f + 1, "of", FOLDS, flush=True)
    return out


def walk_forward(past, this):
    races, first = past + this, len(past)
    scaler = rn.Scaler([r["data"] for r in past])
    items = [rn.tensors(r["data"], scaler) for r in races]
    nets = pretrain(items[:first])
    frozen, out, gbms, t0 = [rn.clone(n) for n in nets], [], None, time.time()
    for k in range(first, len(races)):
        seen = stack(races[:k])
        if (k - first) % GBM_EVERY == 0:
            gbms = boost(seen)
        out.append(record(races[k], nets, frozen, items[k], gbms, seen))
        age = k - np.arange(k + 1)
        for j, net in enumerate(nets):   # only now does the net see this race
            rn.train(net, items[: k + 1], ONLINE["epochs"], ONLINE["lr"], seed=1000 * k + j, weights=np.exp(-age / MEMORY) + 0.1)
        print(out[-1]["year"], out[-1]["name"], f"{time.time() - t0:.0f}s", flush=True)
    return out, nets


def run(year):
    torch.set_num_threads(1)
    races = pickle.load(CACHE.open("rb"))["races"]
    past = [r for r in races if r["event"]["year"] < year]
    this = [r for r in races if r["event"]["year"] == year]
    if past:
        out, nets = walk_forward(past, this)
        torch.save([n.state_dict() for n in nets], CACHE.with_name(f"race_net-{year}.pt"))
    else:
        out = cross_fit(this)
    for i, (rec, v1) in enumerate(zip(out, v1_forecasts(this))):
        rec["v1"] = v1
        if i >= 2:                       # boosting restricted to v1's own training data
            rec["gbmseason"] = fill(fc.fit_gbm(stack(this[:i]), rounds=120), this[i]["data"][fc.FEATURES], 10)
    pickle.dump(out, walk_file(year).open("wb"))
    print("wrote", walk_file(year), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=SEASONS)
    years = sorted(ap.parse_args().years, reverse=True)      # longest first
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        list(pool.map(run, years))


if __name__ == "__main__":
    main()
