# F1 Race Engine

**A neural network that watches every car at once and forecasts a Formula 1 race lap by lap.**

At any lap it gives every driver's position ten laps later, their chance of winning, and the best time to pit. It covers 136 races from 2021 to 2026. At the start of each season it is trained on every earlier season, then walked through the new one race at a time, always forecasting a race before seeing it.

## Results

Position 10 laps ahead (P1–P8, P9 or lower, DNF). Log loss, lower is better. Every model in a row is scored on the same laps, from the third race of each season, where v1 can also forecast.

| Season | Races | This engine | v1 random forest | Nobody moves | Exact | Beats v1 in |
|---|---|---|---|---|---|---|
| 2026 | 23 | **0.808** | 1.127 | 0.976 | 72% | 21 of 21 |
| 2025 | 24 | **0.822** | 1.214 | 1.009 | 73% | 22 of 22 |
| 2024 | 24 | **0.818** | 1.185 | 0.991 | 72% | 22 of 22 |
| 2023 | 22 | **0.901** | 1.229 | 1.094 | 71% | 20 of 20 |
| 2022 | 22 | **0.944** | 1.254 | 1.058 | 69% | 20 of 20 |
| 2021 | 21 | **0.933** | 1.197 | 1.001 | 70% | 19 of 19 |

- **2021 is different.** Nothing comes before it, so each race is forecast by models trained on other 2021 races, including later ones.
- **More data helped a little.** Adding 2021 and retraining each season took 2025 from 0.826 to 0.822.
- **2026 is the cleanest test.** The model design was fixed before any 2026 race was loaded. It also brought new rules and a 22-car grid.
- In 2026 its 90% ranges contained the real result 90.1% of the time. Its favourite at half distance won 70% of races, against 52% for the car leading.

The ensemble weights and the first range width come from the season before (2021 borrows from 2022).

**What each part adds**, scored on 2024: removing attention between cars hurts (0.873 against 0.839). Removing the network's memory of earlier laps does not. It scored slightly better without it (0.824), so the GRU is not earning its place yet.

## How it works

| Part | File | Idea |
|---|---|---|
| Driver and car ratings | `src/v2/ratings.py` | A Kalman filter splits pace into driver and car, using team mates. Starts from zero in 2021 |
| Live pace | `src/v2/pace_model.py` | Ridge regression refitted every lap: tyre wear, fuel, pit loss |
| RaceNet | `src/v2/race_net.py` | A GRU per car, self-attention across cars, three tasks learned together, online learning |
| Ensemble and ranges | `src/v2/combine.py` | Weighted pooling, Sinkhorn for a consistent finish table, adaptive conformal prediction |
| Team behaviour | `src/v2/behaviour.py` | Pit stops as a survival model (AUC 0.81 on 2026), overtaking with circuit effects (AUC 0.89) |
| Tyre wear for planning | `src/v2/tyres.py` | Pooled wear from earlier seasons, adjusted by the live race |
| Pitlane Strategist | `docs/js/strategist.js` | Monte Carlo race simulator that runs in the browser |

### Pit wall assistant

Pause a race on any lap and ask in plain words: "best strategy for Piastri", "what if we stop on lap 40 for Softs", "what if there is a safety car". It returns every realistic plan with expected finish, usual range and the reason. It is not a language model: `docs/js/assistant.js` works out the question, runs the simulator and reports what it computed.

**It cannot see ahead.** `docs/js/snapshot.js` builds a frozen copy of the race holding only what was timed before the chosen driver crossed the line, including for cars behind that had not finished the lap. `tests/snapshot.test.mjs` scrambles everything after that moment in all 136 races and checks that every answer stays identical.

### Driver types and cards

`src/v2/skills.py` measures eight driver skills in ways that cancel the car, then checks whether each one repeats between random halves of the 136 races. The six that do (pace, qualifying, rain, starts, overtaking, tyre care) go into k-means. Verstappen lands in a group of one: first at five skills, 19th of 21 at tyre care. The groups are moderately stable: drivers in the same group stay together in 55% of resampled reruns.

`src/v2/facts.py` writes the card facts from computed numbers, such as how unlikely the pass model thought an overtake was. Being *extra* good in the rain compared with your own dry pace did not repeat at all on 2022–25, so the site does not claim it.

### Strategist check

Stop in the next 6 laps, or stay out? Asked at 788 moments in dry 2026 races and 811 in 2025.

| | 2026, learned rivals | 2026, fixed rules | 2025, learned rivals | 2025, fixed rules |
|---|---|---|---|---|
| Agreed with the team | 71% | 71% | 76% | 73% |
| Always saying "stay out" | 74% | 74% | 77% | 77% |
| Said stop when the team stopped | 42% | 48% | 51% | 52% |
| Said stay when the team stayed | 82% | 79% | 83% | 79% |
| Finish-order error (lower is better) | 1.32 | 1.51 | 1.32 | 1.49 |

It agrees with teams slightly less often than never stopping would, and it spots fewer real stops under the 2026 rules. Treat it as a second opinion. Learned behaviour does clearly improve the simulated finishing order.

## Run it

```bash
pip install -e . pytest
scripts/fetch_data.sh             # 137 races of lap data
python -m src.v2.prepare          # lap tables, pace models, ratings (1 min)
python -m src.v2.ablate           # optional: what each part of the network adds
python -m src.v2.walk             # train and forecast race by race (about an hour on 2 CPU cores)
python -m src.v2.build            # scores and website data
python -m src.v2.cards            # driver skills, k-means groups and card facts
node scripts/backtest.mjs 2026    # strategist check, one season
pytest tests/v2
node --test tests/snapshot.test.mjs # proves the assistant cannot see ahead
python -m http.server -d docs     # open localhost:8000
```

## Limits

- The strategist assumes fresh tyres of every type, sets stint limits and safety-car pit cost by hand, and does not simulate retirements.
- Its overtaking rule and tyre wear shape were adjusted after looking at 2025 races, so its 2025 column is not a fully blind test.
- It has no rain forecast, so advice on a wet or drying track assumes nothing changes.
- Tyre types for laps 1–24 of Miami 2025 are missing from the source feed.
- Belgium 2021 is left out: it ran only a few laps behind the safety car.

## Data

Lap data: [TracingInsights](https://github.com/TracingInsights) (Apache-2.0, built on FastF1). Results and qualifying: [f1db](https://github.com/f1db/f1db) (CC BY 4.0). Not affiliated with Formula 1. The original v1 pipeline is in `src/data`, `src/features` and `src/models`; its design notes are in [`JOURNAL.md`](JOURNAL.md).
