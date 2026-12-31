"""
Driver cards: career numbers since 2021, eight measured skills, a k-means group and the facts.

    python -m src.v2.cards      # writes docs/data/cards.json
"""

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.v2 import behaviour, build, facts, skills
from src.v2.prepare import CACHE, SEASONS
from src.v2.walk import load_walk

K, MIN_REPEAT = 4, 0.30
MIN_STARTS = 8      # fewer races than this say too little about a driver
# Named by reading the group averages in GROUPS order: sorted by how far above average the group is.
GROUPS = [
    ("One of one", "Far ahead on pace, qualifying, rain, starts and overtaking. Tyre care is the exception."),
    ("All-rounders", "Above average as a group at all six skills, and the best at looking after tyres."),
    ("Slow Saturdays", "The weakest group in qualifying, but quick off the line."),
    ("Lost at the lights", "They hold their own in qualifying, then lose places at the start and find it hard to pass."),
]


def standard(S, cols, grid):
    X = S.reindex(grid)[cols]
    X = X.fillna(X.median())
    return ((X - X.mean()) / X.std()).clip(-2.5, 2.5)


def repeatability(items, grid, draws=40, seed=0):
    """Rank agreement between two random halves of the races, averaged over many splits."""
    rng, out = np.random.default_rng(seed), {k: [] for k in skills.SKILLS}
    for _ in range(draws):
        ix = rng.permutation(len(items))
        a, b = (pd.DataFrame(skills.score([items[i] for i in h])) for h in (ix[: len(ix) // 2], ix[len(ix) // 2:]))
        for k in out:
            j = pd.concat([a[k], b[k]], axis=1).reindex(grid).dropna()
            out[k].append(j.corr(method="spearman").iloc[0, 1])
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def cluster(items, S, cols, grid, draws=60, seed=3):
    Z = standard(S, cols, grid)
    lab = KMeans(K, n_init=100, random_state=0).fit_predict(Z)
    rng = np.random.default_rng(seed)
    sil = silhouette_score(Z, lab)
    null = []
    for _ in range(200):     # same skills, dealt out to drivers at random
        N = np.column_stack([rng.permutation(Z[c]) for c in cols])
        null.append(silhouette_score(N, KMeans(K, n_init=10, random_state=0).fit_predict(N)))
    together = np.zeros((len(grid), len(grid)))
    for _ in range(draws):   # redo it all on resampled races
        T = pd.DataFrame(skills.score([items[i] for i in rng.integers(0, len(items), len(items))]))
        l = KMeans(K, n_init=10, random_state=0).fit_predict(standard(T, cols, grid))
        together += l[:, None] == l[None]
    together /= draws
    same = lab[:, None] == lab[None]
    np.fill_diagonal(same, False)
    apart = lab[:, None] != lab[None]
    U, s, Vt = np.linalg.svd(Z - Z.mean(), full_matrices=False)
    xy = U[:, :2] * s[:2]
    if xy[grid.index("VER"), 0] < 0: xy[:, 0] *= -1
    order = sorted(range(K), key=lambda g: -Z[lab == g].mean().mean())
    order = [order[0], order[1], *sorted(order[2:], key=lambda g: -Z[lab == g]["starts"].mean())]
    rank = {g: i for i, g in enumerate(order)}
    return {"group": {d: rank[l] for d, l in zip(grid, lab)}, "xy": {d: [float(v) for v in p] for d, p in zip(grid, xy)},
            "silhouette": float(sil), "null": float(np.mean(null)), "p": float((1 + np.sum(np.array(null) >= sil)) / (len(null) + 1)),
            "together": float(together[same].mean()), "apart": float(together[apart].mean()), "shown": float((s[:2] ** 2).sum() / (s ** 2).sum()),
            "centre": [{c: float(Z[lab == g][c].mean()) for c in cols} for g in order]}


def career(races, d):
    rows = [q["drivers"].set_index("Driver").loc[d] for q in races if d in set(q["drivers"]["Driver"])]
    rows = [r for r in rows if r["Status"] != "Did not start"]
    fin = [int(r["Finish"]) for r in rows if pd.notna(r["Finish"])]
    grid = [int(r["Grid"]) for r in rows if pd.notna(r["Grid"]) and r["Grid"] > 0]
    out = {"starts": len(rows), "wins": fin.count(1), "podiums": sum(f <= 3 for f in fin), "firstOnGrid": grid.count(1), "topTen": sum(f <= 10 for f in fin),
           "retired": sum(r["Status"] == "Retired" for r in rows), "best": min(fin) if fin else None,
           "avgGrid": float(np.mean(grid)), "avgFinish": float(np.mean(fin))}
    return out


def main():
    cache = pickle.load(CACHE.open("rb"))
    races = cache["races"]
    last = races[-1]["drivers"]
    ran = pd.concat([q["drivers"] for q in races])["Driver"].value_counts()
    last = last[last["Driver"].map(ran) >= MIN_STARTS]
    grid = list(last["Driver"])
    model = behaviour.PassModel().fit(races)     # looks back over all six seasons, so it may use them all
    items = skills.collect(races, model)
    S = pd.DataFrame(skills.score(items))
    repeat = repeatability(items, grid)
    cols = [k for k in ("pace", "quali", "rain", "starts", "attack", "tyres")]
    print("repeatability", {k: round(v, 2) for k, v in repeat.items()})
    assert all(repeat[c] > MIN_REPEAT for c in cols), "a clustering skill no longer repeats"
    groups = cluster(items, S, cols, grid)

    walk, odds = load_walk(), {}
    for year in SEASONS[1:]:     # only seasons forecast race by race, each race before it was seen
        pub, _ = build.publish(races, walk, year)
        odds |= {build.key(q): (q["data"], b["finish"]) for q, b in zip(build.season_of(races, year), pub)}
    D = facts.gather(races, items, odds, grid)
    names = {d: n for q in races for d, n in zip(q["drivers"]["Driver"], q["drivers"]["Name"])}
    written = facts.write(D, names)

    raw = S.reindex(grid)
    Z = ((raw - raw.mean()) / raw.std()).clip(-2.5, 2.5)
    wet = {d: sum(d in o["wet"] for o in items if len(o["wet"]) > 8) for d in grid}
    drivers = []
    for d in last.itertuples():
        c = career(races, d.Driver)
        c.update({"laps": D[d.Driver]["laps"], "lapsLed": D[d.Driver]["lead"], "passes": D[d.Driver]["made"]})
        ranks = raw.rank(ascending=False, method="min").loc[d.Driver]
        drivers.append({"code": d.Driver, "name": d.Name, "number": str(d.Number), "team": d.Team, "color": d.Color, "group": groups["group"][d.Driver],
                        "xy": groups["xy"][d.Driver], "wetRaces": wet[d.Driver], "career": c, "facts": written[d.Driver],
                        "skills": {k: None if pd.isna(raw.loc[d.Driver, k]) else [float(Z.loc[d.Driver, k]), int(ranks[k])] for k in skills.SKILLS}})
    out = {"skills": [{"key": k, "name": n, "how": h, "repeat": repeat[k], "used": k in cols} for k, (n, h) in skills.SKILLS.items()],
           "groups": [{"name": n, "about": a} for n, a in GROUPS], "fit": {k: v for k, v in groups.items() if k not in ("group", "xy")},
           "races": len(races), "since": SEASONS[0], "year": SEASONS[-1], "oddsSince": SEASONS[1], "wetRaces": sum(len(o["wet"]) > 8 for o in items), "drivers": drivers}
    (build.OUT / "cards.json").write_text(json.dumps(build.clean(out), separators=(",", ":"), allow_nan=False))
    print({k: v for k, v in groups.items() if k != "xy"})
    for x in drivers:
        print(f"\n{x['code']} #{x['number']} {GROUPS[x['group']][0]} {x['career']}")
        print("  ", {k: v and v[1] for k, v in x["skills"].items()})
        for f in x["facts"]:
            print("   *", f["title"], "|", f["text"])


if __name__ == "__main__":
    main()
