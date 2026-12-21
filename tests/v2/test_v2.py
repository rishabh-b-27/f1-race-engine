import numpy as np
import pytest

from src.v2 import circuit, forecast, frame as framing, pace_model
from tests.v2.fixture import DEG, make_session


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
    feat = forecast.features(f, drivers, params, {"D00": 1800})
    data = forecast.with_target(feat, drivers)
    data = data[data["PositionTarget10"].notna()]
    assert set(forecast.FEATURES) <= set(data.columns)
    assert data["PositionTarget10"].between(1, 10).all()


def test_wet_share_from_field(built):
    s = make_session(rain_from=30)
    f, w = framing.build_frame(s)
    assert w.loc[w["LapNumber"] < 25, "Rainfall"].sum() == 0
    assert w.loc[w["LapNumber"] > 40, "Rainfall"].all()
