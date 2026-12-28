# F1 Race Engine

**A neural network that watches all 20 cars at once and forecasts a Formula 1 race lap by lap.**

At any lap it gives every driver's position ten laps later, their chance of winning, and the best time to pit. It was trained on 2022–24, then walked through 2025 one race at a time, always forecasting a race before seeing it.

## Results on 2025

Position 10 laps ahead (P1–P8, P9 or lower, DNF), averaged over the 22 races v1 can also forecast. Every model is scored on the same rows. Lower log loss is better.

| Model | Log loss | Exact |
|---|---|---|
| **Ensemble** (RaceNet + boosting) | **0.826** | **73%** |
| RaceNet, learning after each race | 0.847 | 71% |
| Gradient boosting | 0.873 | 71% |
| RaceNet, frozen after 2023 | 0.887 | 69% |
| Baseline: nobody moves | 1.009 | 70% |
| Boosting with only v1's training races | 1.011 | 67% |
| v1 random forest | 1.214 | 63% |

- The ensemble beats v1 in 22 of 22 races and the baseline in 22 of 22.
- Its 90% ranges contained the real result 89.6% of the time.
- The model's favourite at half distance won 83% of races. The car leading at half distance won 75%.

All forecasting choices (ensemble weights, training settings, range width) were made on 2024.

**What did not help much:** removing the network's memory of earlier laps barely changes its score on 2024 (0.865 against 0.863). Removing attention between cars hurts a lot (0.913).

## How it works

| Part | File | Idea |
|---|---|---|
| Driver and car ratings | `src/v2/ratings.py` | A Kalman filter splits pace into driver and car, using team mates. Starts from zero in 2022 |
| Live pace | `src/v2/pace_model.py` | Ridge regression refitted every lap: tyre wear, fuel, pit loss |
| RaceNet | `src/v2/race_net.py` | A GRU per car, self-attention across cars, three tasks learned together, online learning |
| Ensemble and ranges | `src/v2/combine.py` | Weighted pooling, Sinkhorn for a consistent finish table, adaptive conformal prediction |
| Team behaviour | `src/v2/behaviour.py` | Pit stops as a survival model (AUC 0.82), overtaking with circuit effects (AUC 0.91) |
| Tyre wear for planning | `src/v2/tyres.py` | Pooled wear from 2022–24, adjusted by the live race |
| Pitlane Strategist | `docs/js/strategist.js` | Monte Carlo race simulator that runs in the browser |

### Pit wall assistant

Pause a race on any lap and ask in plain words: "best strategy for Piastri", "what if we stop on lap 40 for Softs", "what if there is a safety car". It returns every realistic plan with expected finish, usual range and the reason. It is not a language model: `docs/js/assistant.js` works out the question, runs the simulator and reports what it computed.

**It cannot see ahead.** `docs/js/snapshot.js` builds a frozen copy of the race holding only what was timed before the chosen driver crossed the line, including for cars behind that had not finished the lap. `tests/snapshot.test.mjs` scrambles everything after that moment in all 24 races and checks that all 768 answers stay identical.

### Driver types and cards

`src/v2/skills.py` measures eight driver skills in ways that cancel the car, then checks whether each one repeats between random halves of the 92 races. The six that do (pace, qualifying, rain, starts, overtaking, tyre care) go into k-means. Verstappen lands in a group of one: first at five skills, 17th at tyre care. The groups are moderately stable: drivers in the same group stay together in 60% of resampled reruns.

`src/v2/facts.py` writes the card facts from computed numbers, such as how unlikely the pass model thought an overtake was. Being *extra* good in the rain compared with your own dry pace did not repeat at all, so the site does not claim it.

### Strategist check

811 moments in dry races: stop in the next 6 laps, or stay out?

| | Learned rivals | Fixed rules | Always "stay out" |
|---|---|---|---|
| Agreed with the team | 75% | 73% | 77% |
| Said stop when the team stopped | 55% | 58% | 0% |
| Said stay when the team stayed | 81% | 78% | 100% |
| Finish-order error (lower is better) | 1.32 | 1.50 | |

It spots over half of real stops, but its overall agreement is no better than never stopping. Treat it as a second opinion. Learned behaviour does clearly improve the simulated finishing order.

## Run it

```bash
pip install -e . pytest
scripts/fetch_data.sh             # 90 races of lap data
python -m src.v2.prepare          # lap tables, pace models, ratings (1 min)
python -m src.v2.ablate           # optional: what each part of the network adds
python -m src.v2.walk             # train and forecast race by race (about 17 min on 2 CPU cores)
python -m src.v2.build            # scores and website data
python -m src.v2.cards            # driver skills, k-means groups and card facts
node scripts/backtest.mjs         # strategist check
pytest tests/v2
node --test tests/snapshot.test.mjs # proves the assistant cannot see ahead
python -m http.server -d docs     # open localhost:8000
```

## Limits

- The strategist assumes fresh tyres of every type, sets stint limits and safety-car pit cost by hand, and does not simulate retirements.
- Its overtaking rule and tyre wear shape were adjusted after looking at 2025 races, so its table above is not a fully blind test.
- It has no rain forecast, so advice on a wet or drying track assumes nothing changes.
- Tyre types for laps 1–24 of Miami 2025 are missing from the source feed.

## Data

Lap data: [TracingInsights](https://github.com/TracingInsights) (Apache-2.0, built on FastF1). Results and qualifying: [f1db](https://github.com/f1db/f1db) (CC BY 4.0). Not affiliated with Formula 1. The original v1 pipeline is in `src/data`, `src/features` and `src/models`; its design notes are in [`JOURNAL.md`](JOURNAL.md).
