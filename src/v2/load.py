"""
Load race sessions from the public TracingInsights archive (FastF1-derived lap
data, Apache-2.0) with official classifications from f1db.

`load_race` returns an object shaped like a loaded FastF1 session (laps,
weather_data, results, total_laps), so v1's pipeline and v2's run unchanged.
Run scripts/fetch_data.sh once to download the archive.
"""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ARCHIVE = Path(__file__).resolve().parents[2] / "data" / "archive"

# laptimes.json key -> FastF1 column
SECONDS = {"time": "LapTime", "s1": "Sector1Time", "s2": "Sector2Time", "s3": "Sector3Time",
           "sesT": "Time", "lST": "LapStartTime", "pin": "PitInTime", "pout": "PitOutTime"}
PLAIN = {"drv": "Driver", "dNum": "DriverNumber", "team": "Team", "lap": "LapNumber", "pos": "Position",
         "status": "TrackStatus", "compound": "Compound", "life": "TyreLife", "fresh": "FreshTyre",
         "stint": "Stint", "vi1": "SpeedI1", "vi2": "SpeedI2", "vfl": "SpeedFL", "vst": "SpeedST",
         "pb": "IsPersonalBest", "del": "Deleted", "delR": "DeletedReason", "ff1G": "FastF1Generated",
         "iacc": "IsAccurate", "lSD": "LapStartDate"}
NUMERIC = ["LapNumber", "Position", "TyreLife", "Stint", "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST"]
WEATHER = {"wAT": "AirTemp", "wTT": "TrackTemp", "wH": "Humidity", "wP": "Pressure", "wR": "Rainfall",
           "wWD": "WindDirection", "wWS": "WindSpeed"}


class Session:
    def __init__(self, laps, weather, results, total_laps, final_lap):
        self.laps, self.weather_data, self.results = laps, weather, results
        self.total_laps = total_laps    # what teams knew during the race
        self.final_lap = final_lap      # laps the winner actually completed


def _none(values):
    return [None if v == "None" else v for v in values]


@lru_cache(None)
def _people():
    files = (ARCHIVE / "f1db/src/data/drivers").glob("*.yml")
    return [yaml.load(p.read_text(), Loader=yaml.BaseLoader) for p in files]


@lru_cache(None)
def _abbreviations():
    return {d["id"]: d["abbreviation"] for d in _people()}


@lru_cache(None)
def _names():
    return {d["id"]: d["name"] for d in _people()}


# The timing feed renames some places between seasons.
SAME_PLACE = {"Monte Carlo": "Monaco", "Miami Gardens": "Miami", "Marina Bay": "Singapore"}


@lru_cache(None)
def race_calendar(year):
    """Races of a season in order, matched between the two sources by date."""
    by_date = {}
    for info in (ARCHIVE / str(year)).glob("*/Race/session_info.json"):
        s = json.loads(info.read_text())
        by_date[pd.Timestamp(s["t0_date"]).normalize()] = info.parent
    races = []
    for p in sorted((ARCHIVE / f"f1db/src/data/seasons/{year}/races").glob("*/race.yml")):
        r = yaml.load(p.read_text(), Loader=yaml.BaseLoader)
        date = pd.Timestamp(r["date"])
        # Night races can start on the next UTC day.
        folder = min(by_date, key=lambda d: abs((d - date).days))
        if abs((folder - date).days) > 1:
            print(f"no timing archive for {year} {p.parent.name}")
            continue
        folder = by_date[folder]
        c = json.loads((folder / "corners.json").read_text())
        races.append({"year": year, "round": int(r["round"]), "name": folder.parent.name,
                      "country": c["CountryName"], "location": SAME_PLACE.get(c["Location"], c["Location"]), "circuit": r["circuitId"],
                      "date": r["date"], "laps": int(r["laps"]), "scheduled": int(r.get("scheduledLaps") or r["laps"]),
                      "folder": str(folder), "f1db": str(p.parent)})
    return races


@lru_cache(None)
def _colours(year):
    """Each team's usual colour that season, for the races where the feed left it out."""
    seen = {}
    for p in (ARCHIVE / str(year)).glob("*/Race/drivers.json"):
        for d in json.loads(p.read_text())["drivers"]:
            if d.get("tc"):
                seen.setdefault(d["team"], Counter())[d["tc"]] += 1
    return {t: c.most_common(1)[0][0] for t, c in seen.items()}


def _results(race):
    entries = json.loads((Path(race["folder"]) / "drivers.json").read_text())["drivers"]
    by_code = {d["driver"]: d for d in entries}
    rows = []
    for r in yaml.load((Path(race["f1db"]) / "race-results.yml").read_text(), Loader=yaml.BaseLoader):
        d = by_code.get(_abbreviations()[r["driverId"]])
        if d is None:
            print(f"  {race['year']} {race['name']}: no timing entry for {r['driverId']}")
            continue
        pos, laps = r["position"], int(r["laps"] or 0)
        status = {"DNF": "Retired", "NC": "Retired", "DNS": "Did not start", "DNQ": "Did not start",
                  "WD": "Did not start", "DSQ": "Disqualified"}.get(pos)
        if status is None:
            status = "Finished" if laps == race["laps"] else "Lapped"
        rows.append({"Abbreviation": d["driver"], "DriverNumber": r["driverNumber"], "FullName": _names()[r["driverId"]],
                     "TeamName": d["team"], "TeamColor": d.get("tc") or _colours(race["year"]).get(d["team"], "888888"),
                     "GridPosition": pd.to_numeric(r["gridPosition"], errors="coerce"),
                     "Position": pd.to_numeric(pos, errors="coerce"), "ClassifiedPosition": pos,
                     "Status": status, "Points": float(r["points"] or 0)})
    return pd.DataFrame(rows)


def qualifying(race):
    """Best qualifying lap per driver, as percent off the fastest car."""
    def seconds(t):
        if not t:
            return np.nan
        m, s = t.split(":") if ":" in t else ("0", t)
        return 60 * int(m) + float(s)

    rows = yaml.load((Path(race["f1db"]) / "qualifying-results.yml").read_text(), Loader=yaml.BaseLoader)
    best = {}
    for r in rows:
        times = [seconds(r.get(k)) for k in ("q1", "q2", "q3", "time")]
        if np.isfinite(times).any():
            best[_abbreviations()[r["driverId"]]] = float(np.nanmin(times))
    fastest = min(best.values())
    return {d: 100 * (t / fastest - 1) for d, t in best.items()}


def load_race(race):
    folder = Path(race["folder"])
    parts = []
    for p in sorted(folder.glob("*/laptimes.json")):
        d = json.loads(p.read_text())
        t = pd.DataFrame({name: _none(d[k]) for k, name in {**SECONDS, **PLAIN}.items()})
        parts.append(t)
    laps = pd.concat(parts, ignore_index=True)
    for c in SECONDS.values():
        laps[c] = pd.to_timedelta(pd.to_numeric(laps[c], errors="coerce"), unit="s")
    for c in NUMERIC:
        laps[c] = pd.to_numeric(laps[c], errors="coerce")
    laps["LapStartDate"] = pd.to_datetime(laps["LapStartDate"])
    laps["Compound"] = laps["Compound"].where(laps["Compound"].isin(["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]))

    w = json.loads((folder / "weather.json").read_text())
    weather = pd.DataFrame({v: w[k] for k, v in WEATHER.items()})
    weather.insert(0, "Time", pd.to_timedelta(w["wT"], unit="s"))

    # A race cut short by rain or the time limit was not known to be short while it ran.
    # One or two laps lost to extra formation laps were known before lights out.
    known = race["laps"] if race["scheduled"] - race["laps"] <= 2 else race["scheduled"]
    return Session(laps, weather, _results(race), known, race["laps"])
