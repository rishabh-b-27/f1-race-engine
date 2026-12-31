"""
Turn every race of the chosen seasons into lap tables, per-lap pace models and
forecast features, in calendar order, and cache the result.

    python -m src.v2.prepare
"""

import argparse
import pickle
from pathlib import Path

from src.v2 import circuit, forecast, frame as framing, pace_model, ratings
from src.v2.load import load_race, qualifying, race_calendar

CACHE = Path(__file__).resolve().parents[2] / "data" / "processed" / "races.pkl"
SEASONS = (2021, 2022, 2023, 2024, 2025, 2026)
MIN_LAPS = 12   # Belgium 2021 ran three laps behind the safety car: nothing to forecast


def race_pace(params, frame):
    """End-of-race pace per driver as % of a lap, for drivers with enough clean laps."""
    if not params:
        return {}
    p = params[max(params)]
    n = frame[frame["Clean"]].groupby("Driver").size()
    return {d: 100 * v / p["base"] for d, v in p["driver"].items() if n.get(d, 0) >= 10}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", type=int, nargs="*", default=SEASONS)
    args = ap.parse_args()

    races, finals, history, prior = [], [], [], pace_model.GENERIC_PRIOR
    for year in args.seasons:
        for event in race_calendar(year):
            print(year, event["name"], flush=True)
            session = load_race(event)
            table, weather = framing.build_frame(session)
            if table["LapNumber"].max() < MIN_LAPS:
                print("  skipped: too short to forecast")
                continue
            drivers = framing.driver_table(session)
            # The feed keeps a blank lap for cars that never took the start.
            table = table[table["Driver"].isin(drivers.loc[drivers["Status"] != "Did not start", "Driver"])].reset_index(drop=True)
            params = pace_model.checkpoints(table, prior)
            races.append({"event": event, "frame": table, "weather": weather, "drivers": drivers, "params": params,
                          "hazard": circuit.season_hazard(history), "quali": qualifying(event)})
            history.append(circuit.deployments(table))
            if params:
                finals.append(params[max(params)])
                prior = pace_model.update_prior(pace_model.GENERIC_PRIOR, finals)

    weekends = [{"season": r["event"]["year"], "entries": dict(zip(r["drivers"]["Driver"], r["drivers"]["Team"])),
                 "quali": r["quali"], "race": race_pace(r["params"], r["frame"])} for r in races]
    before, theta = ratings.season_by_season(weekends)
    for r, belief in zip(races, before):
        r["rating"] = belief
        feat = forecast.features(r["frame"], r["drivers"], r["params"], belief, r["quali"], r["event"])
        r["data"] = forecast.with_target(feat, r["drivers"])

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("wb") as fh:
        pickle.dump({"races": races, "theta": theta}, fh)
    print("rating noise levels", theta)
    print("wrote", CACHE)


if __name__ == "__main__":
    main()
