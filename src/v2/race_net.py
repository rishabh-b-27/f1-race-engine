"""
RaceNet: one network that watches the whole race.

  1. A GRU per car carries that car's race so far. It only runs forward in time,
     so lap N never sees lap N+1.
  2. Self-attention across the cars on the same lap lets each car look at its
     rivals: who is close, who is on fresher tyres, who has yet to stop.
     Cars are a set, so shuffling them does not change anyone's forecast.
  3. Three heads learn together (multi-task): position in 10 laps, final result,
     and whether the car stops in the next three laps.

It learns online. After pre-training on past seasons it forecasts a race it has
never seen, then takes a few passes over the races so far, then moves on.
"""

import copy

import numpy as np
import torch
from torch import nn

from src.v2.forecast import FEATURES, FINISH_CLASSES

F10, FIN = 10, FINISH_CLASSES


class RaceNet(nn.Module):
    def __init__(self, n_features=len(FEATURES), d=64, heads=4, layers=2, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(2 * n_features, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.gru = nn.GRU(d, d, batch_first=True)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.cars = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.pos10, self.finish, self.pit = nn.Linear(d, F10), nn.Linear(d, FIN), nn.Linear(d, 1)

    def forward(self, x, present):
        """x: races x cars x laps x (features + missing flags). present: races x cars x laps."""
        B, C, T, _ = x.shape
        h = self.inp(x)
        g, _ = self.gru(h.reshape(B * C, T, -1))
        h = (h + g.reshape(B, C, T, -1)).transpose(1, 2).reshape(B * T, C, -1)
        mask = present.transpose(1, 2).reshape(B * T, C)
        live = mask.any(1)
        out = torch.zeros_like(h)
        out[live] = self.cars(h[live], src_key_padding_mask=~mask[live])
        h = self.norm(out).reshape(B, T, C, -1).transpose(1, 2)
        return self.pos10(h), self.finish(h), self.pit(h).squeeze(-1)


class Scaler:
    def __init__(self, tables):
        X = np.concatenate([t[FEATURES].to_numpy(np.float32) for t in tables])
        self.mean, self.std = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6

    def __call__(self, X):
        z = np.clip((X - self.mean) / self.std, -5, 5)
        return np.concatenate([np.nan_to_num(z), np.isnan(z)], -1).astype(np.float32)


def tensors(table, scaler):
    """One race as dense arrays indexed by car and lap, plus each row's place in them."""
    codes = {d: i for i, d in enumerate(sorted(table["Driver"].unique()))}
    c, t = table["Driver"].map(codes).to_numpy(), table["LapNumber"].to_numpy(int) - 1
    C, T = len(codes), t.max() + 1
    x = np.zeros((C, T, 2 * len(FEATURES)), np.float32)
    x[c, t] = scaler(table[FEATURES].to_numpy(np.float32))
    present = np.zeros((C, T), bool); present[c, t] = True

    def grid(col, shift):
        y = np.full((C, T), -100, np.int64)
        v = table[col].to_numpy(float)
        y[c, t] = np.where(np.isnan(v), -100, v - shift)
        return torch.from_numpy(y)

    return {"x": torch.from_numpy(x), "present": torch.from_numpy(present), "rows": (c, t),
            "pos10": grid("PositionTarget10", 1), "finish": grid("FinishTarget", 1), "pit": grid("PitSoon", 0)}


def _batch(items):
    C, T = max(i["x"].shape[0] for i in items), max(i["x"].shape[1] for i in items)
    out = {}
    for k in ("x", "present", "pos10", "finish", "pit"):
        first = items[0][k]
        full = torch.full((len(items), C, T, *first.shape[2:]), -100 if first.dtype == torch.int64 else 0, dtype=first.dtype)
        for b, i in enumerate(items):
            full[b, : i[k].shape[0], : i[k].shape[1]] = i[k]
        out[k] = full
    return out


def loss(net, b):
    p, f, s = net(b["x"], b["present"])
    ce = nn.functional.cross_entropy
    pit = b["pit"] >= 0
    return (ce(p.reshape(-1, F10), b["pos10"].reshape(-1)) + 0.5 * ce(f.reshape(-1, FIN), b["finish"].reshape(-1))
            + 0.5 * nn.functional.binary_cross_entropy_with_logits(s[pit], b["pit"][pit].float()))


def train(net, items, epochs, lr, batch=4, seed=0, noise=0.05, weights=None):
    """weights: how often each race is drawn, so recent races can count for more."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.02)
    steps = max(1, int(np.ceil(len(items) / batch))) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.2)
    w = None if weights is None else np.asarray(weights) / np.sum(weights)
    net.train()
    for _ in range(steps // epochs * epochs):
        pick = rng.choice(len(items), min(batch, len(items)), replace=False, p=w)
        b = _batch([items[i] for i in pick])
        b["x"] = b["x"] + noise * torch.randn_like(b["x"])
        opt.zero_grad()
        l = loss(net, b)
        l.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
    return net


@torch.no_grad()
def predict(nets, item):
    """Average of several nets, returned in the original row order."""
    b, (c, t) = _batch([item]), item["rows"]
    total = None
    for net in nets:
        net.eval()
        p, f, s = net(b["x"], b["present"])
        out = [p[0].softmax(-1), f[0].softmax(-1), s[0].sigmoid()]
        total = out if total is None else [a + o for a, o in zip(total, out)]
    return [(a / len(nets)).numpy()[c, t] for a in total]


def clone(net):
    return copy.deepcopy(net)
