# F1 Race Engine

**Predicting where every Formula 1 driver will be 10 laps from now, using only data available at the current lap.**

F1 Race Engine is a lap-by-lap race outcome model built entirely on public data ([FastF1](https://github.com/theOehrly/Fast-F1)). At any lap *t* it outputs a calibrated probability distribution over each driver's position at lap *t + 10*: P1–P8, P9 or lower, or DNF.

It does not try to reverse-engineer teams' private performance models. Instead, it fuses car pace, driver skill, tyres, weather, race gaps and race state into one coherent predictive system, with strict attention to **no look-ahead leakage**.

---

## How it works

```
FastF1 session ──► Lap preparation ──► Feature engineering ──► Calibrated model ──► Position probabilities
                                         │
                                         ├─ Live car performance (rolling, past laps only)
                                         ├─ Driver ability (Elo: overall, dry, wet delta)
                                         ├─ Tyre compound, age & degradation
                                         ├─ Weather aligned to lap timestamps
                                         ├─ Gaps to cars ahead / behind
                                         └─ Race state (green, SC, VSC, red flag)
```

| Layer | Module | What it does |
|---|---|---|
| Data | `src/data/race_loader.py`, `prepare_laps.py` | Loads a race session and builds a clean driver-lap table |
| Car pace | `src/features/car_performance.py` | Relative team pace vs. the fastest team, computed **only from previous laps** |
| Driver | `src/features/driver_features.py` | Attaches external Elo ratings to separate driver skill from car performance |
| Tyres | `src/features/tyre_degradation.py` | Compound, tyre life and degradation trend |
| Weather | `src/features/weather_alignment.py` | Aligns timestamp-based weather readings to laps |
| Race state | `src/features/race_state.py`, `race_gaps.py` | Track status and gaps to neighbouring cars |
| Target | `src/features/target.py` | Position at *t + 10* (P1–P8 / P9+ / DNF; DNS excluded) |
| Model | `src/models/` | Random Forest with sigmoid probability calibration |

## Validation

Evaluation is **rolling and chronological** across the 2025 season (`tests/test_race_validation.py`). Each race is predicted by a model trained only on the races before it. No future race ever leaks into training.

Metrics: **log loss** (probability quality, the main metric) and accuracy.

<!-- TODO: paste the ROLLING VALIDATION SUMMARY numbers here, ideally with a small table per race -->

## Design decisions

- **Car performance is dynamic, not fixed.** Team pace is re-estimated as the race goes on, because tyres, fuel and damage change the pecking order.
- **Driver skill is a separate feature.** Finishing position alone can't separate a fast driver from a fast car.
- **Probabilities over point predictions.** A calibrated distribution is more useful for strategy questions than a single predicted position.
- Every decision and its reasoning is recorded in [`JOURNAL.md`](JOURNAL.md).

## Quick start

```bash
git clone https://github.com/rishabh-b-27/f1-race-engine.git
cd f1-race-engine
pip install -e . fastf1 pandas scikit-learn pytest
pytest tests/
```

```python
from src.data.race_loader import load_race
from src.data.model_dataset import build_model_dataset

session = load_race(2025, "British Grand Prix")
X, y = build_model_dataset(session)
```

## Roadmap

- [ ] Race simulation layer (`src/simulation/`)
- [ ] Pit-strategy evaluation (`src/strategy/`)
- [ ] Gradient-boosted model comparison
- [ ] Multi-season training

## Known limitations

Raw lap times mix car pace with traffic, fuel load, tyres, safety cars and driver behaviour. The car-performance feature measures *observed relative pace*, not pure car speed. Driver Elo ratings are an external estimate, not ground truth.
