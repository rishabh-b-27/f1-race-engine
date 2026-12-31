"""Remove one part of RaceNet at a time and score it on 2024 (never 2025 or 2026)."""

import json
import pickle

import numpy as np
import torch

from src.v2 import combine, race_net as rn
from src.v2.prepare import CACHE


class NoMemory(torch.nn.Module):
    def forward(self, x):
        return torch.zeros_like(x), None


class NoAttention(torch.nn.Module):
    def forward(self, x, src_key_padding_mask=None):
        return x


def main(seeds=2):
    races = pickle.load(CACHE.open("rb"))["races"]
    past = [r["data"] for r in races if r["event"]["year"] < 2024]
    val = [r["data"] for r in races if r["event"]["year"] == 2024]
    scaler = rn.Scaler(past)
    train, test = [rn.tensors(t, scaler) for t in past], [rn.tensors(t, scaler) for t in val]
    out = []
    for name in ("full", "no attention between cars", "no memory of earlier laps"):
        nets = []
        for s in range(seeds):
            torch.manual_seed(s)
            net = rn.RaceNet()
            if name.startswith("no attention"):
                net.cars = NoAttention()
            if name.startswith("no memory"):
                net.gru = NoMemory()
            nets.append(rn.train(net, train, 20, 3e-3, seed=s))
        score = {"pos10": [], "finish": []}
        for t, item in zip(val, test):
            p, f, _ = rn.predict(nets, item)
            for key, q, col in (("pos10", p, "PositionTarget10"), ("finish", f, "FinishTarget")):
                y = t[col].fillna(0).astype(int).to_numpy() - 1
                score[key].append(combine.nll(q[y >= 0], y[y >= 0]).mean())
        out.append({"name": name, **{k: float(np.mean(v)) for k, v in score.items()}})
        print(out[-1], flush=True)
    CACHE.with_name("ablation.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
