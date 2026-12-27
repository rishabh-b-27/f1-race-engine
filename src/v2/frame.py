"""
Build one lap-level table for a race.

Every value on a row uses information available when that lap ended:
the driver's own timing, the field's timing on the same lap, and weather
readings at or before the lap's completion time.
"""

import numpy as np
import pandas as pd

DRY = ("SOFT", "MEDIUM", "HARD")
WET = ("INTERMEDIATE", "WET")


def lap_state(status):
    """Classify a lap from FastF1's TrackStatus string (one code per change)."""
    s = "" if pd.isna(status) else str(status)
    if "5" in s:
        return "RED"
    if "4" in s:
        return "SC"
    if "6" in s or "7" in s:
        return "VSC"
    if "2" in s:
        return "YELLOW"
    return "GREEN"


def _seconds(series):
    return pd.to_timedelta(series).dt.total_seconds()


def driver_table(session):
    """Driver identity, team colour, grid and final classification."""
    r = session.results.copy()
    out = pd.DataFrame(
        {
            "Driver": r["Abbreviation"].astype(str),
            "Number": r["DriverNumber"].astype(str),
            "Name": r["FullName"].astype(str),
            "Team": r["TeamName"].astype(str),
            "Color": "#" + r["TeamColor"].fillna("888888").astype(str).str.lstrip("#"),
            "Grid": pd.to_numeric(r["GridPosition"], errors="coerce"),
            "Finish": pd.to_numeric(r["Position"], errors="coerce"),
            "Classified": r["ClassifiedPosition"].astype(str),
            "Status": r["Status"].astype(str).str.strip(),
            "Points": pd.to_numeric(r["Points"], errors="coerce").fillna(0),
        }
    )
    return out.reset_index(drop=True)


def weather_by_lap(session, laps):
    """Weather at the moment the race leader completed each lap."""
    weather = session.weather_data.copy()
    weather["T"] = _seconds(weather["Time"])
    weather = weather.sort_values("T")

    leader = (
        laps.dropna(subset=["T"])
        .sort_values("T")
        .groupby("LapNumber", as_index=False)["T"]
        .min()
    )
    cols = ["T", "AirTemp", "TrackTemp", "Humidity", "WindSpeed", "Rainfall"]
    merged = pd.merge_asof(leader, weather[cols], on="T", direction="backward")
    merged["Rainfall"] = merged["Rainfall"].fillna(False).astype(bool)
    merged = merged.sort_values("LapNumber").reset_index(drop=True)

    # Trailing windows only, so lap N never sees laps after N.
    merged["RainShare5"] = merged["Rainfall"].astype(float).rolling(5, min_periods=1).mean()
    merged["TrackTempTrend5"] = merged["TrackTemp"] - merged["TrackTemp"].shift(5)
    merged["TrackTempTrend5"] = merged["TrackTempTrend5"].fillna(0.0)
    return merged.drop(columns="T")


def fill_tyre_gaps(f):
    """
    Timing feeds sometimes drop tyre data (Miami 2025 lost laps 1-24). Tyre age is
    rebuilt from pit exits, which survive the outage. The compound stays UNKNOWN.
    """
    f = f.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    if f["TyreLife"].notna().all():
        return f
    run = f.groupby("Driver")["PitOut"].cumsum()
    f["TyreLife"] = f["TyreLife"].fillna(f.groupby(["Driver", run]).cumcount() + 1.0)
    gap = f.groupby("Driver")["Stint"].transform(lambda s: s.isna().any())
    f.loc[gap, "Stint"] = run[gap] + 1.0
    return f


def build_frame(session):
    laps = session.laps.copy()
    total = int(session.total_laps or laps["LapNumber"].max())
    final = int(getattr(session, "final_lap", None) or total)

    f = pd.DataFrame(
        {
            "Driver": laps["Driver"].astype(str),
            "Team": laps["Team"].astype(str),
            "LapNumber": laps["LapNumber"].astype(int),
            "Position": pd.to_numeric(laps["Position"], errors="coerce"),
            "T": _seconds(laps["Time"]),
            "LapTimeS": _seconds(laps["LapTime"]),
            "Compound": laps["Compound"].fillna("UNKNOWN").astype(str).str.upper(),
            "TyreLife": pd.to_numeric(laps["TyreLife"], errors="coerce"),
            "Stint": pd.to_numeric(laps["Stint"], errors="coerce"),
            "PitIn": laps["PitInTime"].notna(),
            "PitOut": laps["PitOutTime"].notna(),
            "TrackStatus": laps["TrackStatus"].astype(str),
            "IsAccurate": laps["IsAccurate"].fillna(False).astype(bool),
        }
    )
    f = fill_tyre_gaps(f)
    f = f.sort_values(["LapNumber", "Driver"]).reset_index(drop=True)

    # Lap-level race state: the most common state across cars on that lap.
    f["CarState"] = f["TrackStatus"].map(lap_state)
    state = f.groupby("LapNumber")["CarState"].agg(lambda s: s.value_counts().idxmax())
    f["RaceState"] = f["LapNumber"].map(state)

    # Gaps from lap-completion timestamps on the same lap number.
    f = f.sort_values(["LapNumber", "Position"]).reset_index(drop=True)
    timed = f["T"].notna() & f["Position"].notna()
    lead = f[timed].groupby("LapNumber")["T"].transform("min")
    f.loc[timed, "GapToLeader"] = f.loc[timed, "T"] - lead
    prev = f[timed].groupby("LapNumber")["T"].shift(1)
    nxt = f[timed].groupby("LapNumber")["T"].shift(-1)
    f.loc[timed, "GapToAhead"] = (f.loc[timed, "T"] - prev).fillna(0.0)
    f.loc[timed, "GapToBehind"] = (nxt - f.loc[timed, "T"])

    f["LapsRemaining"] = total - f["LapNumber"]
    f["TotalLaps"] = total
    f["FinalLap"] = final

    # Stops and the two-dry-compound rule, from each driver's own history.
    f = f.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    f["StopsDone"] = f.groupby("Driver")["PitIn"].cumsum() - f["PitIn"].astype(int)
    used = []
    for _, g in f.groupby("Driver", sort=False):
        seen = set()
        for c in g["Compound"]:
            seen.add(c)
            dry = len(seen - set(WET))
            used.append(2 if (seen & set(WET)) else dry)
    f["DryCompoundsUsed"] = used
    f["RuleSatisfied"] = f["DryCompoundsUsed"] >= 2
    f["OnWetTyre"] = f["Compound"].isin(WET)

    # Share of running cars on intermediates or wets: the field's own read of the track.
    wet_share = f.groupby("LapNumber")["OnWetTyre"].mean()
    f["FieldWetShare"] = f["LapNumber"].map(wet_share)

    weather = weather_by_lap(session, f)
    f = f.merge(weather, on="LapNumber", how="left")

    # Clean laps: green flag, no pit in/out, accurate timing, not an outlier.
    f["Clean"] = (
        f["LapTimeS"].notna()
        & ~f["PitIn"]
        & ~f["PitOut"]
        & (f["CarState"] == "GREEN")
        & (f["RaceState"] == "GREEN")
        & f["IsAccurate"]
        & (f["LapNumber"] > 1)
    )
    med = f[f["Clean"]].groupby("LapNumber")["LapTimeS"].median()
    f.loc[f["Clean"], "Clean"] = f.loc[f["Clean"], "LapTimeS"] <= 1.07 * f.loc[f["Clean"], "LapNumber"].map(med)

    return f.sort_values(["LapNumber", "Position"]).reset_index(drop=True), weather


def pit_stops(frame):
    """One row per stop: lap entered, compound before and after."""
    rows = []
    for driver, g in frame.sort_values("LapNumber").groupby("Driver"):
        g = g.reset_index(drop=True)
        for i, r in g[g["PitIn"]].iterrows():
            after = g.iloc[i + 1]["Compound"] if i + 1 < len(g) else None
            rows.append(
                {
                    "Driver": driver,
                    "Lap": int(r["LapNumber"]),
                    "From": r["Compound"],
                    "To": after,
                    "RaceState": r["RaceState"],
                }
            )
    return pd.DataFrame(rows, columns=["Driver", "Lap", "From", "To", "RaceState"])


def stints(frame):
    rows = []
    for (driver, stint), g in frame.dropna(subset=["Stint"]).groupby(["Driver", "Stint"]):
        rows.append(
            {
                "Driver": driver,
                "Stint": int(stint),
                "Compound": g["Compound"].mode().iat[0],
                "Start": int(g["LapNumber"].min()),
                "End": int(g["LapNumber"].max()),
                "StartAge": float(np.nan_to_num(g["TyreLife"].min(), nan=1.0)),
            }
        )
    return pd.DataFrame(rows)
