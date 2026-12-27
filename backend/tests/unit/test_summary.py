# resume d'un itineraire : denivele, duree, soleil
import numpy as np
import pytest

from alpineroute.routing import summary
from alpineroute.utils import l93_to_wgs84


def _feature(xy, z=None):
    lon, lat = l93_to_wgs84(xy[:, 0], xy[:, 1])
    z = [None] * len(xy) if z is None else z
    return {"geometry": {"coordinates": [[a, b, c] for a, b, c in zip(lon, lat, z)]},
            "properties": {"dplus_m": 999, "dminus_m": 999}}


def _line(n=101, step=20.0):
    return np.c_[1001000 + np.arange(n) * step, np.full(n, 6541500.0)]


@pytest.fixture
def no_layers(monkeypatch):
    monkeypatch.setattr(summary, "sample_line", lambda xy: None)
    monkeypatch.setattr(summary, "get_trail_gdf", lambda b: None)


def test_dplus_ignores_noise():
    rng = np.random.default_rng(1)
    z = np.linspace(1000, 1500, 2000) + rng.normal(0, 0.8, 2000)
    up, down = summary.dplus_dminus(z)
    assert up == pytest.approx(500, abs=8) and down == 0
    assert np.diff(z).clip(0).sum() > 900       # la somme brute, elle, double


def test_dplus_up_and_down():
    z = np.r_[np.linspace(0, 100, 50), np.linspace(100, 40, 50), np.nan]
    assert summary.dplus_dminus(z) == pytest.approx((100, 60), abs=6)     # au seuil pres
    assert summary.dplus_dminus(np.array([np.nan])) == (0, 0)


def test_without_edition_uses_route_altitudes(no_layers):
    f = _feature(_line(), list(np.linspace(1000, 1200, 101)))
    summary.summarize([f, None], 7)
    p = f["properties"]
    assert p["dplus_m"] == pytest.approx(200, abs=5) and p["dminus_m"] == 0
    assert 0.4 < p["moving_h"] < 1 and p["sun"] is None


def test_unknown_altitudes_keep_dplus(no_layers):
    f = _feature(_line())
    summary.summarize([f], 7)
    assert f["properties"]["dplus_m"] == 999
    assert f["properties"]["moving_h"] == pytest.approx(2 / 4.85, abs=0.02)   # a plat, faute de mieux


def test_terrain_wins_over_route_altitudes(no_layers, monkeypatch):
    def relief(xy):
        x = xy[:, 0] - 1001000
        one = np.ones(len(xy))
        return {"dem": 2000 + 0.1 * x, "slope": 30 * one, "aspect": 180 * one, "roughness": 0 * one}
    monkeypatch.setattr(summary, "sample_line", relief)
    monkeypatch.setattr(summary.radiation, "read_horizons", lambda xy: np.zeros((len(xy), 36), np.float32))
    f = _feature(_line(), [0.0] * 101)
    summary.summarize([f], 7)
    p, c = f["properties"], f["geometry"]["coordinates"]
    assert p["dplus_m"] == pytest.approx(200, abs=5)
    assert c[0][2] == pytest.approx(2000, abs=0.2) and c[-1][2] == pytest.approx(2200, abs=0.2)
    seg = p["sun"]["segments"]
    assert len(seg) == 20 and seg[0]["from_km"] == 0 and seg[-1]["to_km"] == pytest.approx(2, abs=0.01)
    assert [s["at"] for s in seg] == sorted(s["at"] for s in seg) and 0 < seg[0]["at"] < seg[-1]["at"] < 1
    assert seg[5]["sun"][27] > 0.8 and seg[5]["sun"][2] == 0


def test_rough_ground_and_steep_side_are_slower():
    def t(grad=0.0, slope=0.0, rough=0.0, speed=0.0):
        one = np.ones(1)
        return summary.chord_seconds(50 * one, grad * one, slope * one, rough * one, speed * one)[0]
    assert t(slope=30.0) > t() and t(rough=0.5) > t() and t(grad=0.3) > t()
    assert t(rough=0.5, speed=1.0) == pytest.approx(t())
    assert t(speed=0.8) == pytest.approx(t() / 0.8)


def test_repeated_points(no_layers):
    xy = np.repeat(_line(10), 3, axis=0)
    f, still = _feature(xy, [1000.0] * 30), _feature(np.repeat(_line(1), 4, axis=0))
    summary.summarize([f, still], 1)
    assert f["properties"]["moving_h"] > 0 and "moving_h" not in still["properties"]
