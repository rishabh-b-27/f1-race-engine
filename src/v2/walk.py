"""
Walk forward through 2024 and 2025, one race at a time.

2022-23   pre-training
2024      every choice is made here: ensemble weights, temperature, conformal threshold
2025      the exam. Each race is forecast before the models have seen it.

    python -m src.v2.walk

Writes data/processed/walk.pkl with every out-of-sample forecast.
"""

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.v2 import forecast as fc, race_net as rn
from src.v2.prepare import CACHE

OUT = CACHE.with_name("walk.pkl")
SEEDS = 3
ONLINE = dict(epochs=2, lr=5e-4)
MEMORY = 24        # races over which online training forgets
GBM_EVERY = 3      # refit boosting every few races


def fill(m, X, classes):
    return np.clip(m.predict(X), 1e-6, 1).reshape(len(X), classes)


def v1_forecasts(races):
    """v1 as it was: calibrated random forest, trained on earlier 2025 races only."""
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


def main():
    torch.set_num_threads(2)
    races = pickle.load(CACHE.open("rb"))["races"]
    year = np.array([r["event"]["year"] for r in races])
    past = [r["data"] for r, y in zip(races, year) if y < 2024]
    scaler = rn.Scaler(past)
    items = [rn.tensors(r["data"], scaler) for r in races]
    first = len(past)

    t0 = time.time()
    nets, frozen = [], []
    for s in range(SEEDS):
        torch.manual_seed(s)
        net = rn.train(rn.RaceNet(), items[:first], 20, 3e-3, seed=s)
        nets.append(net); frozen.append(rn.clone(net))
    print(f"pre-trained {SEEDS} nets, {sum(p.numel() for p in nets[0].parameters())} weights each, {time.time() - t0:.0f}s", flush=True)

    out, g10, gfin = [], None, None
    for k in range(first, len(races)):
        d = races[k]["data"]
        seen = pd.concat([r["data"] for r in races[:k]], ignore_index=True)
        if (k - first) % GBM_EVERY == 0:
            g10 = fc.fit_gbm(seen, rounds=120)
            gfin = fc.fit_gbm(seen, "FinishTarget", fc.FINISH_CLASSES, rounds=60)
        X = d[fc.FEATURES]
        rec = {"year": int(year[k]), "name": races[k]["event"]["name"]}
        rec["net10"], rec["netfin"], rec["netpit"] = rn.predict(nets, items[k])
        rec["frozen10"] = rn.predict(frozen, items[k])[0]
        rec["gbm10"], rec["gbmfin"] = fill(g10, X, 10), fill(gfin, X, fc.FINISH_CLASSES)
        rec["persist10"] = fc.persistence_table(seen)[fc.current_class(d) - 1]
        out.append(rec)
        age = k - np.arange(k + 1)
        for j, net in enumerate(nets):   # only now does the net see this race
            rn.train(net, items[: k + 1], ONLINE["epochs"], ONLINE["lr"], seed=1000 * k + j, weights=np.exp(-age / MEMORY) + 0.1)
        print(rec["year"], rec["name"], f"{time.time() - t0:.0f}s", flush=True)

    this = [r for r, y in zip(races, year) if y == 2025]
    v1 = v1_forecasts(this)
    recs25 = [r for r in out if r["year"] == 2025]
    for i, (rec, r) in enumerate(zip(recs25, this)):
        rec["v1"] = v1[i]
        if i >= 2:                       # boosting restricted to v1's own training data
            only = pd.concat([q["data"] for q in this[:i]], ignore_index=True)
            rec["gbm2025only"] = fill(fc.fit_gbm(only, rounds=120), r["data"][fc.FEATURES], 10)
    pickle.dump(out, OUT.open("wb"))
    torch.save([n.state_dict() for n in nets], OUT.with_name("race_net.pt"))
    print("wrote", OUT, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
