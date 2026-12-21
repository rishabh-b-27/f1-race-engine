"""Load a full season of race sessions through FastF1, with an on-disk cache."""

from pathlib import Path

import fastf1

CACHE = Path(__file__).resolve().parents[2] / ".fastf1-cache"


def enable_cache():
    CACHE.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE))


def race_calendar(year):
    """Rounds of a season that have a Grand Prix race session, in order."""
    enable_cache()
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    rounds = []
    for _, event in schedule.iterrows():
        rounds.append(
            {
                "round": int(event["RoundNumber"]),
                "name": str(event["EventName"]),
                "country": str(event["Country"]),
                "location": str(event["Location"]),
                "date": str(event["EventDate"].date()),
            }
        )
    return rounds


def load_race(year, round_number):
    """Load laps, weather, results and race-control messages for one race."""
    enable_cache()
    session = fastf1.get_session(year, round_number, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=True)
    return session
