# v2 status

Work in progress on the `v2` branch. Everything below runs and is tested on a synthetic race; the real 2025 data has not been pulled yet.

## Built

- `src/v2/frame.py`: lap table per race with race state, timestamp gaps, stops, two-compound rule, weather per lap (air, track, humidity, wind, rain, 5-lap rain share, track temperature trend) and the share of the field on intermediates or wets.
- `src/v2/pace_model.py`: ridge lap-time model refitted at every lap on clean laps so far, pulled toward season priors (driver pace, compound offset, degradation, curvature, lap slope, slick/wet penalties), plus pit loss from green-flag stops.
- `src/v2/circuit.py`: SC and VSC hazards learned from earlier races; per-circuit overtaking thresholds.
- `src/v2/forecast.py`: gradient-boosted position-in-10-laps forecast with weather, pace and tyre features; chronological validation against v1 and a persistence baseline; leave-one-race-out forecasts for display; permutation importance.
- `src/v2/build.py`: runs the season and exports `docs/data/season.json` and `docs/data/races/NN.json`.
- `docs/js/strategist.js`: Pitlane Strategist, a Monte Carlo race simulator and strategy search that runs in the browser and Node.
- `docs/`: static site for GitHub Pages (season, race replay with timing tower and charts, strategist panel, model page).
- `scripts/backtest.mjs`: strategist backtest against real pit stops.
- `tests/v2/`: unit tests on a synthetic FastF1-shaped session.

## Remaining

1. Pull 2025 with `python -m src.v2.build --year 2025` (needs `livetiming.formula1.com`, `api.jolpi.ca`, `api.multiviewer.app`).
2. Run `node scripts/backtest.mjs`.
3. Check the site on real data, fix anything the real data exposes.
4. Update the README with real results, merge to `main`, enable GitHub Pages from `/docs`.
