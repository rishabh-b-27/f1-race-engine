"""
Build F1 Race Engine v2 for a season and export the website data.

    python -m src.v2.build --year 2025

Steps per race, in calendar order: load the session, build the lap table,
refit the pace model at every lap (using only laps so far, pulled toward
priors learned from earlier races), learn safety-car hazards from earlier
races, and assemble forecast features. Then the position forecast is
validated chronologically, compared with v1 and a persistence baseline,
and every race is exported as JSON for the site.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.v2 import circuit, forecast, frame as framing, pace_model
from src.v2.load import load_race, race_calendar

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "data"
WORK = ROOT / "data" / "processed"


def r(x, n=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), n)


def elo_table():
    path = ROOT / "data" / "raw" / "driver_ratings.csv"
    t = pd.read_csv(path)
    return dict(zip(t["Driver"], t["OverallElo"]))


def process_season(year, limit=None):
    cal = race_calendar(year)[: limit or None]
    elo = elo_table()
    prior = pace_model.GENERIC_PRIOR
    finals, history, races = [], [], []
    for event in cal:
        print(f"Round {event['round']}: {event['name']}", flush=True)
        try:
            session = load_race(year, event["round"])
            laps_frame, weather = framing.build_frame(session)
        except Exception as ex:  # a race with no published timing is skipped, and reported
            print(f"  skipped: {ex}")
            continue
        drivers = framing.driver_table(session)
        hazard = circuit.season_hazard(history)
        params = pace_model.checkpoints(laps_frame, prior)
        feat = forecast.features(laps_frame, drivers, params, elo)
        data = forecast.with_target(feat, drivers)
        data = data[data["PositionTarget10"].notna()].copy()
        races.append(
            {
                "event": event,
                "frame": laps_frame,
                "weather": weather,
                "drivers": drivers,
                "params": params,
                "prior": prior,
                "hazard": hazard,
                "passDelta": circuit.pass_delta(event["location"]),
                "features": feat,
                "data": data,
                "session": session,
            }
        )
        history.append(circuit.deployments(laps_frame))
        if params:
            finals.append(params[max(params)])
            prior = pace_model.update_prior(pace_model.GENERIC_PRIOR, finals)
    return races


def v1_validation(races):
    """v1's own pipeline and calibrated random forest, validated the same chronological way."""
    from sklearn.metrics import accuracy_score, log_loss

    from src.data.model_dataset import build_model_dataset
    from src.models.calibrated import create_calibrated_model

    sets = []
    for race in races:
        try:
            X, y = build_model_dataset(race["session"])
            sets.append((race["event"]["name"], X, y))
        except Exception as ex:
            print(f"  v1 features failed for {race['event']['name']}: {ex}")
    rows = []
    for k in range(2, len(sets)):
        Xtr = pd.concat([s[1] for s in sets[:k]], ignore_index=True).fillna(0)
        ytr = pd.concat([s[2] for s in sets[:k]], ignore_index=True)
        name, Xte, yte = sets[k]
        Xte = Xte.reindex(columns=Xtr.columns, fill_value=0).fillna(0)
        m = create_calibrated_model().fit(Xtr, ytr)
        p = np.full((len(Xte), 10), 1e-6)
        raw = m.predict_proba(Xte)
        for j, c in enumerate(m.classes_):
            p[:, int(c) - 1] = raw[:, j]
        p /= p.sum(1, keepdims=True)
        rows.append(
            {
                "race": name,
                "logLoss": float(log_loss(yte, p, labels=forecast.CLASSES)),
                "accuracy": float(accuracy_score(yte, np.array(forecast.CLASSES)[p.argmax(1)])),
            }
        )
    return rows


def export_race(race, probs):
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
            ]
            for row in g.sort_values("Position").itertuples()
        ]
    fc = {}
    data = race["data"].reset_index(drop=True)
    for i, row in data.iterrows():
        fc.setdefault(int(row["LapNumber"]), {})[row["Driver"]] = [r(x, 3) for x in probs[i]]
    params = {}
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
        "params": params,
        "hazard": {k: r(v, 4) for k, v in race["hazard"].items()},
        "passDelta": race["passDelta"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-v1", action="store_true")
    args = ap.parse_args()

    races = process_season(args.year, args.limit)
    datasets = [(x["event"]["name"], x["data"]) for x in races]

    print("Validating v2 forecast chronologically", flush=True)
    validation = forecast.evaluate(datasets)
    print("Leave-one-race-out forecasts for display", flush=True)
    probs = forecast.leave_one_out(datasets)
    print("Feature importance", flush=True)
    imp = forecast.importance(datasets)
    v1 = [] if args.skip_v1 else v1_validation(races)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "races").mkdir(exist_ok=True)
    season = {"year": args.year, "races": [], "validation": validation, "v1": v1, "importance": imp}
    for race in races:
        name = race["event"]["name"]
        payload = export_race(race, probs[name])
        slug = f"{race['event']['round']:02d}"
        (OUT / "races" / f"{slug}.json").write_text(json.dumps(payload, separators=(",", ":")))
        winner = next((x for x in payload["drivers"] if x["finish"] == 1), None)
        wet = any(w["rain"] for w in payload["weather"])
        season["races"].append(
            {
                "round": payload["round"], "slug": slug, "name": name, "country": payload["country"],
                "location": payload["location"], "date": payload["date"], "laps": payload["totalLaps"],
                "winner": winner and {"code": winner["code"], "name": winner["name"], "team": winner["team"], "color": winner["color"]},
                "wet": wet,
                "sc": sum(1 for v in payload["state"].values() if v == "SC"),
                "vsc": sum(1 for v in payload["state"].values() if v == "VSC"),
            }
        )
    (OUT / "season.json").write_text(json.dumps(season, separators=(",", ":")))
    WORK.mkdir(parents=True, exist_ok=True)
    print(f"Exported {len(races)} races to {OUT}")


if __name__ == "__main__":
    main()
