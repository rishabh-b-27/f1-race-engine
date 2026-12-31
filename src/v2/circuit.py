"""Safety-car hazards learned from earlier races, plus circuit overtaking difficulty."""

# Pace advantage (seconds per lap) a following car needs to pass on track.
# Hand-set from how hard each circuit is to overtake at; documented as an assumption.
PASS_DELTA = {
    "Monaco": 2.5,
    "Marina Bay": 1.4,
    "Singapore": 1.4,
    "Budapest": 1.2,
    "Zandvoort": 1.2,
    "Imola": 1.2,
    "Suzuka": 1.0,
    "Barcelona": 0.9,
    "Melbourne": 0.8,
    "Montréal": 0.7,
    "Miami": 0.7,
    "Silverstone": 0.6,
    "Spielberg": 0.55,
    "Mexico City": 0.6,
    "Austin": 0.5,
    "São Paulo": 0.45,
    "Shanghai": 0.45,
    "Sakhir": 0.45,
    "Jeddah": 0.45,
    "Baku": 0.4,
    "Spa-Francorchamps": 0.4,
    "Monza": 0.4,
    "Las Vegas": 0.4,
    "Lusail": 0.55,
    "Yas Island": 0.6,
    "Yas Marina": 0.6,
}
DEFAULT_PASS_DELTA = 0.7

GENERIC_HAZARD = {"sc": 0.011, "vsc": 0.007, "scLaps": 4.0, "vscLaps": 2.0}


def deployments(frame):
    """Count SC and VSC periods and their lengths from the lap-level race state."""
    states = frame.groupby("LapNumber")["RaceState"].first().sort_index().tolist()
    out = {"laps": len(states), "sc": [], "vsc": []}
    run, kind = 0, None
    for s in states + ["END"]:
        k = s.lower() if s in ("SC", "VSC") else None
        if k == kind and k is not None:
            run += 1
            continue
        if kind is not None:
            out[kind].append(run)
        kind, run = k, 1 if k else 0
    return out


def season_hazard(history):
    """Per-lap deployment probability and mean length, shrunk toward a generic prior."""
    laps = sum(h["laps"] for h in history)
    prior_laps = 300.0
    res = {}
    for k in ("sc", "vsc"):
        n = sum(len(h[k]) for h in history)
        res[k] = (n + GENERIC_HAZARD[k] * prior_laps) / (laps + prior_laps)
        lengths = [x for h in history for x in h[k]]
        res[k + "Laps"] = (sum(lengths) + 3 * GENERIC_HAZARD[k + "Laps"]) / (len(lengths) + 3)
    return res


def pass_delta(location):
    return PASS_DELTA.get(location, DEFAULT_PASS_DELTA)


# One-off sporting rules that change what a legal strategy is.
SPECIAL_RULES = {
    (2023, "lusail"): {"maxStint": 18},   # 18-lap limit on every tyre set
    (2025, "monaco"): {"minStops": 2},    # two mandatory stops, dropped again for 2026
    (2025, "lusail"): {"maxStint": 25},   # 25-lap limit
    (2026, "lusail"): {"maxStint": 27},   # 27-lap limit
}
