"""
Facts that need this engine: each one joins lap data across four seasons, or uses the odds
from its own models. Every fact is a template filled with computed numbers, and
carries how the driver ranks among the 2025 grid so the cards can pick the unusual ones.
"""

import numpy as np
import pandas as pd

POINTS = dict(zip(range(1, 11), (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)))


def label(r):
    return f"{r['event']['year']} {r['event']['name'].replace('Grand Prix', 'GP')}"


def _runs(mask):
    """Longest run of True: (length, start index)."""
    best, n, at = (0, 0), 0, 0
    for i, m in enumerate(mask):
        n, at = (n + 1, at if n else i) if m else (0, 0)
        if n > best[0]:
            best = (n, at)
    return best


def gather(races, items, finish_odds, grid):
    """finish_odds: (year, round) -> (data table, finish matrix), only for races forecast unseen."""
    D = {d: {"near": {}, "beat": {}, "lost": {}, "pos": np.zeros(21), "half": 0, "full": 0, "lead": 0, "leadlost": 0, "laps": 0,
             "pit": 0.0, "stops": 0, "train": (0,), "metro": (0,), "long": None, "odds": None, "exp": 0.0, "made": 0, "lap1": 0, "scLaps": 0} for d in grid}
    for r, o in zip(races, items):
        f = r["frame"]
        res = r["drivers"].set_index("Driver")
        ran = f[f["Position"].notna()].sort_values("LapNumber")
        halfway = ran[ran["LapNumber"] == max(1, int(f["FinalLap"].iat[0]) // 2)].set_index("Driver")["Position"]
        loss = r["params"][max(r["params"])]["pitLoss"] if r["params"] else 22.0
        for d, g in ran.groupby("Driver"):
            if d not in D:
                continue
            x = D[d]
            pos = g["Position"].to_numpy(int)
            np.add.at(x["pos"], np.minimum(pos, 20), 1)
            x["laps"] += len(g); x["lead"] += int((pos == 1).sum())
            fin = res["Finish"].get(d)
            if fin != 1:
                x["leadlost"] += int((pos == 1).sum())
            x["half"] += POINTS.get(int(halfway.get(d, 99)), 0)
            x["full"] += POINTS.get(int(fin), 0) if pd.notna(fin) else 0
            x["pit"] += loss * int(g["PitIn"].sum()); x["stops"] += int(g["PitIn"].sum())
            x["lap1"] += o["gain"].get(d, 0)
            # Longest run of lap times that all fit inside three tenths.
            t, clean, lap = g["LapTimeS"].to_numpy(float), g["Clean"].to_numpy(bool), g["LapNumber"].to_numpy(int)
            i = 0
            for j in range(len(t)):
                if not clean[j] or (j and lap[j] != lap[j - 1] + 1):
                    i = j + 1 if not clean[j] else j
                    if not clean[j]:
                        continue
                while np.nanmax(t[i:j + 1]) - np.nanmin(t[i:j + 1]) > 0.3:
                    i += 1
                if j - i + 1 > x["metro"][0]:
                    x["metro"] = (j - i + 1, label(r), int(lap[i]), int(lap[j]))
        # Who ran right behind whom.
        for lap, g in ran[ran["RaceState"] == "GREEN"].groupby("LapNumber"):
            g = g.sort_values("Position")
            for a, b, ta, tb in zip(g["Driver"][:-1], g["Driver"][1:], g["T"][:-1], g["T"][1:]):
                if 0 <= tb - ta < 2:
                    for u, v in ((a, b), (b, a)):
                        if u in D:
                            D[u]["near"][v] = D[u]["near"].get(v, 0) + 1
        P = o["pass"]
        if len(P):
            for (a, b), g in P.sort_values("lap").groupby(["ahead", "behind"]):
                if b in D:
                    ok = ~g["ok"].astype(bool).to_numpy()
                    ok[1:] &= np.diff(g["lap"].to_numpy()) == 1
                    n, at = _runs(ok)
                    if n > D[b]["train"][0]:
                        D[b]["train"] = (n, a, label(r), int(g["lap"].iat[at]))
            fair = P[~P["trouble"]]
            after = {(d, l): p for d, l, p in zip(ran["Driver"], ran["LapNumber"], ran["Position"])}
            for q in fair.itertuples():
                if q.behind in D:
                    D[q.behind]["exp"] += q.p; D[q.behind]["made"] += q.ok
                if q.ok:
                    if q.behind in D: D[q.behind]["beat"][q.ahead] = D[q.behind]["beat"].get(q.ahead, 0) + 1
                    if q.ahead in D: D[q.ahead]["lost"][q.behind] = D[q.ahead]["lost"].get(q.behind, 0) + 1
                    team = res["Team"]
                    held = after.get((q.behind, q.lap + 2), 99) < after.get((q.ahead, q.lap + 2), 0)
                    # A car more than 0.8s off its own pace was in trouble or giving the place back.
                    if q.behind in D and held and q.wet == 0 and q.lap >= 6 and q.slow < 0.8 and team.get(q.behind) != team.get(q.ahead):   # swaps between team mates may be orders
                        if D[q.behind]["long"] is None or q.p < D[q.behind]["long"][0]:
                            D[q.behind]["long"] = (float(q.p), q.ahead, label(r), q.lap, q.pos)
        key = (r["event"]["year"], r["event"]["round"])
        if key in finish_odds:
            t, m = finish_odds[key]
            t = t.reset_index(drop=True)
            for d, g in t[(t["LapNumber"] >= 3) & (t["FinishTarget"] <= 20)].groupby("Driver"):
                fin = int(g["FinishTarget"].iat[0])
                if d in D and fin <= 10:
                    chance = m[g.index, :fin].sum(1)
                    k = int(chance.argmin())
                    if D[d]["odds"] is None or chance[k] < D[d]["odds"][0]:
                        D[d]["odds"] = (float(chance[k]), fin, label(r), int(g["LapNumber"].iat[k]), int(g["Position"].iat[k]))
    return D


def _odds(p):
    """1 in N, rounded the way the number deserves. The pass model is only tested down to about 1 in 1,000."""
    n = 1 / max(p, 1e-3)
    return "less than 1 in 1,000" if p < 1e-3 else f"about 1 in {round(n) if n < 20 else round(n / 5) * 5 if n < 100 else round(n / 10) * 10 if n < 500 else round(n / 50) * 50}"


def write(D, names, per_card=4):
    """Pick each driver's most unusual facts. Returns driver -> list of {title, text}."""
    sur = lambda d: names.get(d, d).removesuffix(" Jr.").split(" ")[-1]
    top = lambda q: max(q.items(), key=lambda z: z[1]) if q else (None, 0)
    kinds = {}

    def add(kind, values, make, low=False, need=lambda x, v: True):
        """values: driver -> number. Rank 1 is the most extreme on this grid."""
        v = {d: x for d, x in values.items() if x is not None and need(D[d], x)}
        for i, d in enumerate(sorted(v, key=lambda k: v[k] if low else -v[k])):
            kinds.setdefault(d, []).append((i + 1, kind, *make(d, v[d], i + 1)))

    best = lambda i, words: f" That is the {words} on the grid." if i == 1 else f" Only {'one driver has' if i == 2 else 'two drivers have'} a bigger number." if i <= 3 else ""
    add("beat", {d: top(x["beat"])[1] for d, x in D.items()}, lambda d, v, i: ("Favourite target", f"Has overtaken {sur(top(D[d]['beat'])[0])} on track {v} times.{best(i, 'most one driver has passed any other')}"), need=lambda x, v: v >= 5)
    add("lost", {d: top(x["lost"])[1] for d, x in D.items()}, lambda d, v, i: ("Bogey driver", f"{sur(top(D[d]['lost'])[0])} has overtaken {sur(d)} on track {v} times, more than anyone else has."), need=lambda x, v: v >= 5 and sorted(x["lost"].values())[-2:] != [v, v])
    add("long", {d: x["long"] and x["long"][0] for d, x in D.items()}, lambda d, v, i: ("The long shot", f"Passed {sur(D[d]['long'][1])} for P{D[d]['long'][4]} on lap {D[d]['long'][3]} of the {D[d]['long'][2]}. The model gave that move a chance of {_odds(v)}."), low=True, need=lambda x, v: v < 0.03)
    add("odds", {d: x["odds"] and x["odds"][0] for d, x in D.items()}, lambda d, v, i: ("Against the odds", f"On lap {D[d]['odds'][3]} of the {D[d]['odds'][2]} he was P{D[d]['odds'][4]}, and the neural network put his chance of finishing P{D[d]['odds'][1]} or better at {_odds(v)}. He finished P{D[d]['odds'][1]}."), low=True, need=lambda x, v: v < 0.1)
    add("near", {d: top(x["near"])[1] / x["laps"] for d, x in D.items()}, lambda d, v, i: ("Racing neighbour", f"Has spent {top(D[d]['near'])[1]} racing laps within two seconds of {sur(top(D[d]['near'])[0])}. No other car has been near him as often."))
    add("train", {d: x["train"][0] for d, x in D.items()}, lambda d, v, i: ("Stuck", f"Spent {v} laps in a row within two seconds of {sur(D[d]['train'][1])} at the {D[d]['train'][2]} without getting past." + (" That is the longest wait on the grid." if i == 1 else "")))
    add("metro", {d: x["metro"][0] for d, x in D.items()}, lambda d, v, i: ("Human metronome", f"Set {v} laps in a row that all fit inside three tenths of a second, at the {D[d]['metro'][1]} (laps {D[d]['metro'][2]} to {D[d]['metro'][3]})."))
    half = {d: (x["half"] - x["full"]) / max(x["full"], 40) for d, x in D.items()}
    txt = lambda d: f"If every Grand Prix since 2022 had stopped at half distance, he would have scored {D[d]['half']} points instead of {D[d]['full']}."
    add("fade", half, lambda d, v, i: ("Better at half time", txt(d)), need=lambda x, v: v > 0.05)
    add("finish", half, lambda d, v, i: ("Second-half driver", txt(d)), low=True, need=lambda x, v: v < -0.05)
    ratio = {d: x["made"] / x["exp"] for d, x in D.items() if x["exp"] > 20}
    line = lambda d: f"Given his pace and the gaps, the model expected {D[d]['exp']:.0f} overtakes since 2022. He made {D[d]['made']}."
    add("made", ratio, lambda d, v, i: ("Beats the model", line(d)), need=lambda x, v: v > 1.15)
    add("short", ratio, lambda d, v, i: ("Model expected more", line(d)), low=True, need=lambda x, v: v < 0.85)
    add("lap1", {d: x["lap1"] for d, x in D.items()}, lambda d, v, i: ("Lap one hero", f"Has gained {v:.0f} places on opening laps since 2022, after subtracting the ones he lost.{best(i, 'most')}"), need=lambda x, v: v >= 25)
    add("lap1bad", {d: x["lap1"] for d, x in D.items()}, lambda d, v, i: ("Lap one tax", f"Has lost {-v:.0f} more places than he gained on opening laps since 2022. Starting near the front leaves more to lose."), low=True, need=lambda x, v: v <= -20)
    add("led", {d: x["leadlost"] for d, x in D.items()}, lambda d, v, i: ("Led, didn't win", f"Has led {v} laps in races he did not win.{best(i, 'most')}"), need=lambda x, v: v >= 10)
    add("pit", {d: x["pit"] / 60 for d, x in D.items()}, lambda d, v, i: ("Time in the pits", f"His {D[d]['stops']} pit stops since 2022 have cost him about {v:.0f} minutes in total."), need=lambda x, v: x["stops"] > 100)
    add("home", {d: x["pos"].max() / x["pos"].sum() for d, x in D.items()}, lambda d, v, i: ("Home position", f"Has spent {100 * v:.0f}% of all his racing laps in P{D[d]['pos'].argmax()}, more than in any other place."))

    used, out = {}, {}
    # Drivers with the fewest standout facts choose first, so nobody is left with leftovers.
    for d in sorted(D, key=lambda k: sorted(f[0] for f in kinds[k])[:4]  , reverse=True):
        pick = []
        while len(pick) < per_card:
            left = [f for f in kinds[d] if f not in pick]
            pick.append(min(left, key=lambda f: f[0] + 1.5 * used.get(f[1], 0) - (3 if f[1] in ("long", "odds") else 0)))
            used[pick[-1][1]] = used.get(pick[-1][1], 0) + 1
        pick.sort(key=lambda f: f[0])
        out[d] = [{"title": f[2], "text": f[3]} for f in pick]
    return out
