"""
Score the walk-forward forecasts and export the website data for 2025.

    python -m src.v2.prepare   # lap tables, pace models, ratings
    python -m src.v2.walk      # race-by-race training and forecasting
    python -m src.v2.build     # this file: ensemble, scores, docs/data/*.json
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.v2 import behaviour, circuit, combine, forecast, frame as framing, ratings, tyres
from src.v2.prepare import CACHE, race_pace
from src.v2.walk import OUT as WALK

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "data"
YEAR = 2025


def r(x, n=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), n)


def export_race(race, pub, typical):
    ev, f, d = race["event"], race["frame"], race["drivers"]
    total = int(f["TotalLaps"].iloc[0])
    by_lap = {}
    for lap, g in f.groupby("LapNumber"):
        by_lap[int(lap)] = [
            [
                row.Driver,
                None if pd.isna(row.Position) else int(row.Position),
                r(row.GapToLeader, 2),
                r(row.GapToAhead, 2),
                r(row.LapTimeS, 3),
                row.Compound[0] if row.Compound != "UNKNOWN" else "?",
                None if pd.isna(row.TyreLife) else int(row.TyreLife),
                bool(row.PitIn),
                bool(row.PitOut),
                int(row.StopsDone),
                bool(row.RuleSatisfied),
                row.CarState,
                r(row.T, 2),      # session clock at the line: lets the site know who has crossed it yet
            ]
            for row in g.sort_values("Position").itertuples()
        ]
    fc, outlook = {}, {}
    data = race["data"].reset_index(drop=True)
    known = data["LapNumber"] + forecast.HORIZON <= data["FinalLap"]
    for i, row in enumerate(data[["LapNumber", "Driver"]].itertuples(index=False)):
        lap, code = int(row.LapNumber), row.Driver
        if known.iat[i]:
            fc.setdefault(lap, {})[code] = [r(x, 3) for x in pub["p10"][i]] + [int(sum(1 << k for k in range(10) if pub["sets"][i, k]))]
        q = pub["finish"][i]
        outlook.setdefault(lap, {})[code] = [r(q[0], 3), r(q[:3].sum(), 3), r(q[:10].sum(), 3), r(q[20], 3), r(pub["pit"][i], 3)]
    params = {}
    clean_laps = f[f["Clean"]]
    for lap, p in race["params"].items():
        params[int(lap)] = {
            "base": r(p["base"]),
            "driver": {k: r(v) for k, v in p["driver"].items()},
            "offset": {k: r(v) for k, v in p["offset"].items()},
            "deg": {k: r(v, 4) for k, v in p["deg"].items()},
            "quad": {k: r(v, 5) for k, v in p["quad"].items()},
            "lapSlope": r(p["lapSlope"], 4),
            "slickWet": r(p["slickWet"]),
            "wetDry": r(p["wetDry"]),
            "sigma": r(p["sigma"]),
            "pitLoss": r(p["pitLoss"], 2),
            "pitSamples": p["pitSamples"],
            "cleanLaps": p["cleanLaps"],
        }
        g = clean_laps[clean_laps["LapNumber"] <= lap].groupby("Compound")["TyreLife"].agg(["size", "mean"])
        plan = tyres.plan(p, {c: (v["size"], v["mean"]) for c, v in g.iterrows()}, typical)
        params[int(lap)]["plan"] = {k: {c: r(v, 5) for c, v in plan[k].items()} for k in plan}
    w = race["weather"]
    stops = framing.pit_stops(f)
    st = framing.stints(f)
    return {
        "round": ev["round"],
        "name": ev["name"],
        "country": ev["country"],
        "location": ev["location"],
        "date": ev["date"],
        "totalLaps": total,
        "drivers": [
            {
                "code": x.Driver, "number": x.Number, "name": x.Name, "team": x.Team, "color": x.Color,
                "grid": None if pd.isna(x.Grid) else int(x.Grid),
                "finish": None if pd.isna(x.Finish) else int(x.Finish),
                "classified": x.Classified, "status": x.Status, "points": r(x.Points, 1),
            }
            for x in d.itertuples()
        ],
        "laps": by_lap,
        "state": {int(k): v for k, v in f.groupby("LapNumber")["RaceState"].first().items()},
        "weather": [
            {
                "lap": int(x.LapNumber), "air": r(x.AirTemp, 1), "track": r(x.TrackTemp, 1),
                "humidity": r(x.Humidity, 0), "wind": r(x.WindSpeed, 1), "rain": bool(x.Rainfall),
                "rainShare": r(x.RainShare5, 2),
            }
            for x in w.itertuples()
        ],
        "wetShare": {int(k): r(v, 2) for k, v in f.groupby("LapNumber")["FieldWetShare"].first().items()},
        "stops": stops.to_dict("records"),
        "stints": st.to_dict("records"),
        "forecast": fc,
        "outlook": outlook,
        "circuit": ev.get("circuit"),
        **circuit.SPECIAL_RULES.get((ev.get("year"), ev.get("circuit")), {}),
        "params": params,
        "hazard": {k: r(v, 4) for k, v in race["hazard"].items()},
        "passDelta": circuit.pass_delta(ev["location"]),
    }


def clean(x):
    """NaN is not valid JSON and browsers reject it, so missing values become null."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x.item() if isinstance(x, np.generic) else x


def labels(d, col):
    """Zero-based class per row, -1 where there is no label."""
    return d[col].fillna(0).astype(int).to_numpy() - 1


def finish_baseline(train):
    """Finish frequencies by current position and race quarter, from past races."""
    t = train[train["FinishTarget"].notna() & train["Position"].notna()]
    table = np.full((4, 20, 21), 0.25)
    q = np.minimum((t["RaceProgress"] * 4).astype(int), 3)
    np.add.at(table, (q, t["Position"].astype(int).clip(1, 20) - 1, labels(t, "FinishTarget")), 1)
    table /= table.sum(-1, keepdims=True)
    return lambda d: table[np.minimum((d["RaceProgress"] * 4).astype(int), 3), d["Position"].fillna(20).astype(int).clip(1, 20) - 1]


def publish(races, walk):
    """Fit the pooling weights on 2024, then produce 2025's published forecasts."""
    pairs = [(q, w) for q, w in zip(races[-len(walk):], walk)]
    old = [(q["data"], w) for q, w in pairs if w["year"] == YEAR - 1]
    new = [(q["data"], w) for q, w in pairs if w["year"] == YEAR]

    def prep(rows, keys, col):
        out = []
        for d, w in rows:
            y = labels(d, col); k = y >= 0
            out.append(([w[n][k] for n in keys], y[k]))
        return out

    w10 = combine.fit_pool(prep(old, ("net10", "gbm10"), "PositionTarget10"))
    wfin = combine.fit_pool(prep(old, ("netfin", "gbmfin"), "FinishTarget"))
    p10 = lambda w: combine.pool([w["net10"], w["gbm10"]], w10)
    cal = [(p10(w)[labels(d, "PositionTarget10") >= 0], labels(d, "PositionTarget10")[labels(d, "PositionTarget10") >= 0]) for d, w in old]
    sets = combine.conformal(cal, [(p10(w), labels(d, "PositionTarget10")) for d, w in new])
    out = []
    for (d, w), s in zip(new, sets):
        raw = combine.pool([w["netfin"], w["gbmfin"]], wfin)
        out.append({"p10": p10(w), "sets": s, "finishRaw": raw,
                    "finish": combine.sinkhorn(raw, d["LapNumber"].to_numpy()), "pit": w["netpit"]})
    return out, {"pos10": w10.round(3).tolist(), "finish": wfin.round(3).tolist()}


NAMES = [("ensemble", "Ensemble (published)", "RaceNet and boosting pooled, weights fitted on 2024"),
         ("net10", "RaceNet, online", "GRU + cross-car attention, keeps learning after each race"),
         ("frozen10", "RaceNet, frozen", "Same network, never updated after 2023"),
         ("gbm10", "Gradient boosting", "LightGBM on 2022 onward"),
         ("gbm2025only", "Gradient boosting, 2025 only", "Same features, only v1's training races"),
         ("v1", "v1 random forest", "Calibrated forest, earlier 2025 races only"),
         ("persist10", "Nobody moves", "How often each position holds for 10 laps")]


def leaderboard(races, walk, pub):
    """Every model on exactly the same rows: rounds 3 onward, where v1 can also forecast."""
    this = [q for q in races if q["event"]["year"] == YEAR]
    recs = [w for w in walk if w["year"] == YEAR]
    per = []
    for i, (q, w, b) in enumerate(zip(this, recs, pub)):
        if w["v1"] is None:
            continue
        d = q["data"].reset_index(drop=True)
        d["row"] = d.index
        m = d[d["PositionTarget10"].notna()].merge(w["v1"], on=["Driver", "LapNumber"], how="inner")
        ix, y = m["row"].to_numpy(), labels(m, "PositionTarget10")
        forecasts = {k: w[k][ix] for k in ("net10", "frozen10", "gbm10", "gbm2025only", "persist10")}
        forecasts["ensemble"] = b["p10"][ix]
        forecasts["v1"] = m[list(range(10))].to_numpy(float)
        cover = b["sets"][ix, y]
        row = {"race": q["event"]["name"], "samples": len(y), "coverage": float(cover.mean()), "setSize": float(b["sets"][ix].sum(1).mean())}
        for k, p in forecasts.items():
            row[k] = {"logLoss": float(combine.nll(p, y).mean()), "accuracy": float((p.argmax(1) == y).mean()),
                      "within1": float((np.abs(p.argmax(1) - y) <= 1).mean())}
        moved = y != np.minimum(m["Position"].fillna(20).to_numpy(int), 9) - 1
        row["moved"] = {k: [float(combine.nll(p, y)[moved].sum()), int(moved.sum())] for k, p in forecasts.items()}
        per.append(row)
    rng, board = np.random.default_rng(0), []
    draws = rng.integers(0, len(per), (4000, len(per)))
    ens = np.array([x["ensemble"]["logLoss"] for x in per])
    for key, name, note in NAMES:
        l = np.array([x[key]["logLoss"] for x in per])
        gap = (l - ens)[draws].mean(1)
        board.append({"key": key, "name": name, "note": note, "logLoss": float(l.mean()),
                      "accuracy": float(np.mean([x[key]["accuracy"] for x in per])),
                      "within1": float(np.mean([x[key]["within1"] for x in per])),
                      "movedLogLoss": float(sum(x["moved"][key][0] for x in per) / sum(x["moved"][key][1] for x in per)),
                      "gap": [float(np.quantile(gap, 0.025)), float(np.quantile(gap, 0.975))],
                      "racesWon": int((ens < l).sum())})
    return board, per


def reliability(pairs, bins=10):
    p = np.concatenate([a.ravel() for a, _ in pairs])
    hit = np.concatenate([(np.arange(a.shape[1]) == y[:, None]).ravel() for a, y in pairs])
    k = np.minimum((p * bins).astype(int), bins - 1)
    return [{"p": float(p[k == i].mean()), "rate": float(hit[k == i].mean()), "n": int((k == i).sum())} for i in range(bins) if (k == i).any()]


def finish_scores(races, pub):
    this = [q for q in races if q["event"]["year"] == YEAR]
    out = {"model": [], "baseline": [], "unconstrained": [], "quarter": [], "leaderQuarter": []}
    for i, (q, b) in enumerate(zip(this, pub)):
        past = pd.concat([x["data"] for x in races if (x["event"]["year"], x["event"]["round"]) < (YEAR, q["event"]["round"])], ignore_index=True)
        d = q["data"].reset_index(drop=True)
        y = labels(d, "FinishTarget"); k = y >= 0
        out["model"].append(combine.nll(b["finish"][k], y[k]).mean())
        out["unconstrained"].append(combine.nll(b["finishRaw"][k], y[k]).mean())
        out["baseline"].append(combine.nll(finish_baseline(past)(d)[k], y[k]).mean())
        fav, lead = [], []
        for frac in (0.1, 0.25, 0.5, 0.75):
            g = d[d["LapNumber"] == max(1, round(frac * d["FinalLap"].iat[0]))]
            fav.append(bool(y[g.index[b["finish"][g.index, 0].argmax()]] == 0))
            lead.append(bool(y[g["Position"].idxmin()] == 0))
        out["quarter"].append(fav); out["leaderQuarter"].append(lead)
    return {"logLoss": float(np.mean(out["model"])), "baseline": float(np.mean(out["baseline"])),
            "unconstrained": float(np.mean(out["unconstrained"])), "at": [0.1, 0.25, 0.5, 0.75],
            "favouriteWins": np.mean(out["quarter"], 0).tolist(), "leaderWins": np.mean(out["leaderQuarter"], 0).tolist()}


def rating_history(races):
    """Skill and car belief before each 2025 race."""
    rows = []
    for q in races:
        if q["event"]["year"] == YEAR:
            team = dict(zip(q["drivers"]["Driver"], q["drivers"]["Team"]))
            rows.append({"race": q["event"]["name"], "round": q["event"]["round"],
                         "drivers": {d: [r(v["skill"]), r(v["skillSd"]), r(v["car"]), team[d]] for d, v in q["rating"].items()}})
    return rows


def driver_profiles(races, theta):
    """Each 2025 driver's rating after the season, its history, and the team-mate record behind it."""
    weekends = [{"season": q["event"]["year"], "entries": dict(zip(q["drivers"]["Driver"], q["drivers"]["Team"])),
                 "quali": q["quali"], "race": race_pace(q["params"], q["frame"])} for q in races]
    before, filt = ratings.run(weekends, theta)
    last = races[-1]["drivers"]
    now = filt.table(dict(zip(last["Driver"], last["Team"])))
    out = []
    for d in last.itertuples():
        history = [[w["season"], q["event"]["round"], r(-b[d.Driver]["skill"]), r(1.645 * b[d.Driver]["skillSd"])]
                   for w, q, b in zip(weekends, races, before) if d.Driver in b]
        shared = {}
        for w in weekends:
            if d.Driver in w["entries"]:
                for m, t in w["entries"].items():
                    if m != d.Driver and t == w["entries"][d.Driver]:
                        shared.setdefault((w["season"], m, t), []).append(w)
        mates = []
        for (year, m, team), ws in shared.items():
            # Positive means this driver was faster than the team mate, in % of a lap.
            gap = {k: [w[k][m] - w[k][d.Driver] for w in ws if m in w[k] and d.Driver in w[k]] for k in ("quali", "race")}
            if len(gap["quali"]) >= 4:
                mates.append({"year": year, "mate": m, "team": team, **{k: {
                    "gap": r(np.median(v)) if v else None, "ahead": sum(x > 0 for x in v), "n": len(v)} for k, v in gap.items()}})
        out.append({"code": d.Driver, "name": d.Name, "team": d.Team, "color": d.Color, "pace": r(-now[d.Driver]["skill"]),
                    "range": r(1.645 * now[d.Driver]["skillSd"]), "car": r(-now[d.Driver]["car"]), "history": history, "mates": mates})
    return sorted(out, key=lambda x: -x["pace"])


def main():
    cache = pickle.load(CACHE.open("rb"))
    races, walk = cache["races"], pickle.load(WALK.open("rb"))
    this = [q for q in races if q["event"]["year"] == YEAR]
    pub, weights = publish(races, walk)
    board, per = leaderboard(races, walk, pub)
    pairs = []
    for q, b in zip(this, pub):
        y = labels(q["data"], "PositionTarget10")
        pairs.append((b["p10"][y >= 0], y[y >= 0]))
    typical = tyres.typical([q for q in races if q["event"]["year"] < YEAR])
    print("typical tyres (% of a lap)", {c: {k: round(float(v), 4) for k, v in typical[c].items()} for c in tyres.DRY}, "from", typical["laps"], "laps")
    beh = behaviour.fit_all([q for q in races if q["event"]["year"] < YEAR], this)

    (OUT / "races").mkdir(parents=True, exist_ok=True)
    season = {"year": YEAR, "races": [], "board": board, "perRace": per, "weights": weights,
              "coverage": float(np.average([x["coverage"] for x in per], weights=[x["samples"] for x in per])),
              "setSize": float(np.average([x["setSize"] for x in per], weights=[x["samples"] for x in per])),
              "reliability": reliability(pairs), "finish": finish_scores(races, pub), "ratings": rating_history(races),
              "behaviour": beh["scores"], "passCircuits": {q["event"]["name"]: beh["pass"]["circuits"].get(q["event"]["circuit"], 0) for q in this},
              "trainLaps": int(sum(len(q["frame"]) for q in races if q["event"]["year"] < YEAR)),
              "driverLaps": int(sum(len(q["frame"]) for q in this))}
    ablation = CACHE.with_name("ablation.json")
    if ablation.exists():
        season["ablation"] = json.loads(ablation.read_text())
    for q, b in zip(this, pub):
        payload = export_race(q, b, typical)
        slug = f"{q['event']['round']:02d}"
        (OUT / "races" / f"{slug}.json").write_text(json.dumps(clean(payload), separators=(",", ":"), allow_nan=False))
        winner = next((x for x in payload["drivers"] if x["finish"] == 1), None)
        season["races"].append({
            "round": payload["round"], "slug": slug, "name": payload["name"], "country": payload["country"],
            "location": payload["location"], "date": payload["date"], "laps": payload["totalLaps"],
            "winner": winner and {k: winner[k] for k in ("code", "name", "team", "color")},
            "wet": max(payload["wetShare"].values()) > 0.3,
            "sc": sum(v == "SC" for v in payload["state"].values()), "vsc": sum(v == "VSC" for v in payload["state"].values())})
    (OUT / "season.json").write_text(json.dumps(clean(season), separators=(",", ":"), allow_nan=False))
    (OUT / "drivers.json").write_text(json.dumps(clean(driver_profiles(races, cache["theta"])), separators=(",", ":"), allow_nan=False))
    (OUT / "behaviour.json").write_text(json.dumps(clean(beh), separators=(",", ":"), allow_nan=False))
    for x in board:
        print(f"{x['name']:32s} log loss {x['logLoss']:.4f}  exact {x['accuracy']:.3f}  within1 {x['within1']:.3f}  movers {x['movedLogLoss']:.3f}  gap CI {x['gap'][0]:.3f}..{x['gap'][1]:.3f}  ensemble better in {x['racesWon']}/{len(per)}")
    print("coverage", round(season["coverage"], 3), "set size", round(season["setSize"], 2), "weights", weights)
    print("finish", season["finish"])


if __name__ == "__main__":
    main()
