# calage des vitesses : retrouver un reglage connu, et les chiffres versionnes en accord avec config
import json

import numpy as np
import pytest

from alpineroute import config
from bench import calibrate as cal


def _fake(n_traces=8, n=120, down=900.0, seed=0):
    rng = np.random.default_rng(seed)
    m = n_traces * n
    d = {"length": np.full(m, 50.0), "grad": rng.uniform(-0.8, 0.8, m), "slope": rng.uniform(0, 40, m),
         "rough": np.zeros(m), "on": np.ones(m), "glacier": np.zeros(m), "lc": np.ones(m), "trail": np.ones(m)}
    d["trail"][::3] = 3
    pace = cal.model_pace(d, 600, down, trail={"trail_t3": 0.8})
    d["seconds"] = pace * d["length"] * np.exp(rng.normal(0, 0.05, m))
    return d, np.repeat(np.arange(n_traces), n)


def test_recovers_known_values():
    d, tid = _fake()
    d["trail"][d["trail"] == 3] = np.where(np.abs(d["grad"][d["trail"] == 3]) > 0.3, 1, 3)
    p = cal.fit(d, tid)
    assert p["TRAIL_SPEED.trail_t3"]["value"] == pytest.approx(0.8, abs=0.04)
    lo, hi = p["TRAIL_SPEED.trail_t3"]["ci95"]
    assert lo <= p["TRAIL_SPEED.trail_t3"]["value"] <= hi


def test_few_traces_give_no_interval():
    d, tid = _fake(n_traces=3)
    assert cal.fit(d, tid)["VERTICAL_SPEED_UP_MH"]["ci95"] is None


def test_each_trace_weighs_the_same():
    v = np.r_[np.full(100, 1.0), 5.0, 6.0, 7.0]
    tid = np.r_[np.zeros(100), 1, 2, 3]
    assert cal._median_by_trace(v, tid) == 5.0


def test_versioned_values_are_the_ones_in_use():
    with open(cal.OUT, encoding="utf-8") as f:
        params = json.load(f)["parameters"]
    for name, p in params.items():
        if p["in_use"] is None:
            continue
        const, _, key = name.partition(".")
        value = getattr(config, const)
        assert (value[key] if key else value) == p["in_use"], name
        # hors de l'intervalle mesure : il faut dire pourquoi
        assert p.get("in_ci95", True) or p.get("note"), name


def test_clock_keeps_the_whole_line():
    xy = np.c_[np.arange(6) * 10.0, np.zeros(6)]
    t = np.array([np.nan, 0, 0, 20, 15, 40])
    line, clock = cal.clean_clock(xy, t)
    assert len(line) == 5 and np.allclose(clock, [0, 10, 20, 30, 40])
