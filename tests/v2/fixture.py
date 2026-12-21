"""
A synthetic race shaped like a FastF1 session, for unit tests only.
Known degradation rates and pit loss let the tests check the fit recovers them.
"""

import numpy as np
import pandas as pd

TEAMS = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India", "Juliet"]
DEG = {"SOFT": 0.10, "MEDIUM": 0.06, "HARD": 0.03}
OFFSET = {"SOFT": 0.0, "MEDIUM": 0.4, "HARD": 0.8}


class FakeSession:
    def __init__(self, laps, weather, results, total):
        self.laps, self.weather_data, self.results, self.total_laps = laps, weather, results, total


def make_session(total=50, seed=1, pit_loss=21.0, sc_laps=(20, 21, 22), rain_from=None):
    rng = np.random.default_rng(seed)
    drivers = [f"D{i:02d}" for i in range(20)]
    pace = {d: 0.12 * i for i, d in enumerate(drivers)}
    plan = {d: (("MEDIUM", "HARD") if i % 2 == 0 else ("SOFT", "HARD")) for i, d in enumerate(drivers)}
    stop_lap = {d: 18 + (i % 7) for i, d in enumerate(drivers)}
    rows, clock = [], {d: 0.0 for d in drivers}
    for lap in range(1, total + 1):
        for d in drivers:
            first = lap <= stop_lap[d]
            comp = plan[d][0] if first else plan[d][1]
            age = lap if first else lap - stop_lap[d]
            t = 90 + pace[d] + OFFSET[comp] + DEG[comp] * age - 0.05 * lap + rng.normal(0, 0.15)
            if lap == 1:
                t += 6
            state = "4" if lap in sc_laps else "1"
            if lap in sc_laps:
                t += 25
            pit_in = lap == stop_lap[d]
            pit_out = lap == stop_lap[d] + 1
            if pit_in:
                t += pit_loss * 0.4
            if pit_out:
                t += pit_loss * 0.6
            clock[d] += t
            rows.append(
                dict(Driver=d, DriverNumber=str(drivers.index(d)), Team=TEAMS[drivers.index(d) // 2], LapNumber=float(lap),
                     Time=pd.Timedelta(seconds=clock[d]), LapTime=pd.Timedelta(seconds=t), Compound=comp,
                     TyreLife=float(age), Stint=1.0 if first else 2.0,
                     PitInTime=pd.Timedelta(seconds=clock[d]) if pit_in else pd.NaT,
                     PitOutTime=pd.Timedelta(seconds=clock[d] - t) if pit_out else pd.NaT,
                     TrackStatus=state, IsAccurate=not (pit_in or pit_out or lap == 1))
            )
    laps = pd.DataFrame(rows)
    laps["Position"] = laps.groupby("LapNumber")["Time"].rank(method="first").astype(float)
    times = np.arange(0, clock[drivers[-1]] + 60, 60.0)
    rain = [rain_from is not None and s > rain_from * 90 for s in times]
    weather = pd.DataFrame(
        dict(Time=pd.to_timedelta(times, unit="s"), AirTemp=24.0, TrackTemp=38 - times / 1000, Humidity=50.0,
             Pressure=1010.0, Rainfall=rain, WindDirection=180, WindSpeed=2.0)
    )
    final = laps[laps["LapNumber"] == total].sort_values("Position")
    results = pd.DataFrame(
        dict(Abbreviation=final["Driver"].values, DriverNumber=final["DriverNumber"].values,
             FullName=["Driver " + x for x in final["Driver"]], TeamName=final["Team"].values,
             TeamColor="3366cc", GridPosition=np.arange(1, 21), Position=np.arange(1, 21),
             ClassifiedPosition=[str(i) for i in range(1, 21)], Status="Finished", Points=0.0)
    )
    return FakeSession(laps, weather, results, total)
