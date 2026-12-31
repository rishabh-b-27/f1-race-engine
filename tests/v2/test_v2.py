import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from src.v2 import behaviour, circuit, combine, forecast, frame as framing, pace_model, race_net, ratings
from tests.v2.fixture import DEG, make_session

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def built():
    s = make_session()
    f, w = framing.build_frame(s)
    return s, f, w


def test_frame_states_gaps_and_rule(built):
    s, f, w = built
    assert set(f.loc[f["LapNumber"].isin([20, 21, 22]), "RaceState"]) == {"SC"}
    leaders = f[f["Position"] == 1]
    assert np.allclose(leaders["GapToLeader"], 0)
    assert (f["GapToAhead"].dropna() >= 0).all()
    last = f[f["LapNumber"] == 50]
    assert last["RuleSatisfied"].all()
    assert not f[f["LapNumber"] == 5]["RuleSatisfied"].any()
    assert len(w) == 50 and w["RainShare5"].max() == 0


def test_no_lookahead_in_pace_fit(built):
    s, f, _ = built
    drivers = sorted(f["Driver"].unique())
    a = pace_model.fit(f[f["LapNumber"] <= 30], drivers, pace_model.GENERIC_PRIOR)
    g = f.copy()
    g.loc[g["LapNumber"] > 30, "LapTimeS"] += 50
    b = pace_model.fit(g[g["LapNumber"] <= 30], drivers, pace_model.GENERIC_PRIOR)
    assert a["deg"] == b["deg"] and a["base"] == b["base"]


def test_recovers_degradation_and_pit_loss(built):
    s, f, _ = built
    params = pace_model.checkpoints(f, pace_model.GENERIC_PRIOR)
    p = params[50]
    for c in ("SOFT", "MEDIUM", "HARD"):
        assert abs(p["deg"][c] - DEG[c]) < 0.03, (c, p["deg"][c])
    assert abs(p["pitLoss"] - 21.0) < 3.0
    assert p["driver"]["D19"] - p["driver"]["D00"] == pytest.approx(0.12 * 19, abs=0.4)


def test_hazards_and_forecast_features(built):
    s, f, _ = built
    dep = circuit.deployments(f)
    assert dep["sc"] == [3]
    hz = circuit.season_hazard([dep])
    assert hz["sc"] > circuit.GENERIC_HAZARD["sc"] * 0.5
    drivers = framing.driver_table(s)
    params = pace_model.checkpoints(f, pace_model.GENERIC_PRIOR)
    codes = list(drivers["Driver"])
    rating = {d: {"car": 0.0, "skill": 0.0, "sd": 0.3} for d in codes}
    feat = forecast.features(f, drivers, params, rating, {d: 0.1 for d in codes}, {"location": "Testville"})
    data = forecast.with_target(feat, drivers)
    data = data[data["PositionTarget10"].notna()]
    assert set(forecast.FEATURES) <= set(data.columns)
    assert data["PositionTarget10"].between(1, 10).all()


def test_wet_share_from_field(built):
    s = make_session(rain_from=30)
    f, w = framing.build_frame(s)
    assert w.loc[w["LapNumber"] < 25, "Rainfall"].sum() == 0
    assert w.loc[w["LapNumber"] > 40, "Rainfall"].all()


def _toy_net():
    torch.manual_seed(0)
    x = torch.randn(1, 6, 12, 2 * len(forecast.FEATURES))
    return race_net.RaceNet().eval(), x, torch.ones(1, 6, 12, dtype=torch.bool)


def test_race_net_cannot_see_the_future():
    net, x, present = _toy_net()
    changed = x.clone()
    changed[:, :, 7:] += 5
    for a, b in zip(net(x, present), net(changed, present)):
        assert torch.allclose(a[:, :, :7], b[:, :, :7], atol=1e-5)
        assert not torch.allclose(a[:, :, 7:], b[:, :, 7:], atol=1e-3)


def test_race_net_does_not_care_about_car_order():
    net, x, present = _toy_net()
    order = torch.tensor([3, 0, 5, 1, 4, 2])
    assert torch.allclose(net(x, present)[0][:, order], net(x[:, order], present)[0], atol=1e-5)


def test_kalman_filter_separates_driver_from_car():
    rng = np.random.default_rng(0)
    car, skill = {"A": -0.6, "B": 0.0, "C": 0.6}, {"p": -0.3, "q": 0.1, "r": 0.0, "s": 0.0, "t": 0.1, "u": 0.1}
    weekends = []
    for k in range(40):
        teams = dict(zip("pqrstu", "AABBCC")) if k < 20 else dict(zip("pqrstu", "CABABC"))  # drivers swap cars
        lap = lambda: {d: car[t] + skill[d] + rng.normal(0, 0.1) for d, t in teams.items()}
        weekends.append({"season": 2020, "entries": teams, "quali": lap(), "race": lap()})
    belief = ratings.run(weekends)[0][-1]
    assert min(belief, key=lambda d: belief[d]["skill"]) == "p"


def test_sinkhorn_gives_each_place_to_one_car():
    p = np.random.default_rng(0).dirichlet(np.ones(21) * 0.3, 20)
    out = combine.sinkhorn(p, np.ones(20), rounds=200)
    assert np.allclose(out.sum(1), 1) and (out[:, :20].sum(0) < 1.02).all()


@pytest.mark.skipif(not (ROOT / "docs/data/2026/behaviour.json").exists(), reason="needs built data")
def test_browser_and_python_models_agree():
    b = json.loads((ROOT / "docs/data/2026/behaviour.json").read_text())
    js = """import fs from 'node:fs'; import * as s from './docs/js/strategist.js'
    s.setBehaviour(JSON.parse(fs.readFileSync('docs/data/2026/behaviour.json')))
    console.log(JSON.stringify([s.pitChance({age: 17, compound: 'HARD', stops: 1}, 41, 57, 1, 0, 1, 0.6, 0.1), s.passChance('monaco', 0.8, 0.7)]))"""
    got = json.loads(subprocess.run(["node", "--input-type=module", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    one = lambda v: np.array([v], float)
    x = behaviour.pit_design(one(17), np.array(["HARD"]), one(41), one(57), one(1), one(0), one(1), one(1), one(0.6), one(0.1))[0]
    y = behaviour.pass_design(one(0.8), one(0.7))[0]
    sig = lambda z: 1 / (1 + np.exp(-z))
    assert got[0] == pytest.approx(sig(x @ list(b["pit"].values())), abs=1e-6)
    assert got[1] == pytest.approx(sig(y @ list(b["pass"]["terms"].values()) + b["pass"]["circuits"]["monaco"]), abs=1e-6)
