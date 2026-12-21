"""Write the synthetic test race as site-format JSON, for the JavaScript tests only."""

import json
from pathlib import Path

import numpy as np

from src.v2 import build, circuit, forecast, frame as framing, pace_model
from tests.v2.fixture import make_session


def main():
    s = make_session(total=50)
    f, w = framing.build_frame(s)
    drivers = framing.driver_table(s)
    params = pace_model.checkpoints(f, pace_model.GENERIC_PRIOR)
    feat = forecast.features(f, drivers, params, {})
    data = forecast.with_target(feat, drivers)
    data = data[data["PositionTarget10"].notna()]
    race = {
        "event": {"round": 0, "name": "Synthetic Test Grand Prix", "country": "Test", "location": "Testville", "date": "2025-01-01"},
        "frame": f, "weather": w, "drivers": drivers, "params": params,
        "hazard": circuit.season_hazard([]), "passDelta": 0.7, "data": data,
    }
    probs = np.full((len(data), 10), 0.1)
    out = Path(__file__).with_name("dev_race.json")
    out.write_text(json.dumps(build.export_race(race, probs), separators=(",", ":")))
    print(out)


if __name__ == "__main__":
    main()
