# resume d'un itineraire : denivele, duree, soleil
from unittest.mock import patch

import geopandas as gpd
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


def test_dplus_does_not_depend_on_where_sampling_starts():
    # faux plat bossele, bosses de 5 a 6 m tous les 60 m : juste au seuil
    fine = np.arange(0, 6000)
    z = 1000 + 2.7 * np.sin(fine / 9.5) + 1.5 * np.sin(fine / 2.3) + 0.03 * fine
    raw, smooth = ([summary.dplus_dminus(z[k::5], step=s)[0] for k in range(5)] for s in (None, summary.STEP_M))
    assert np.ptp(smooth) < np.ptp(raw) / 2
    ramp = np.linspace(1000, 1300, 400)
    assert summary.dplus_dminus(ramp, step=5.0)[0] == pytest.approx(300, abs=5)      # les bouts ne sont pas rabotes


def test_dplus_up_and_down():
    z = np.r_[np.linspace(0, 100, 50), np.linspace(100, 40, 50), np.nan]
    assert summary.dplus_dminus(z) == pytest.approx((100, 60), abs=6)     # au seuil pres
    assert summary.dplus_dminus(np.array([np.nan])) == (0, 0)


def test_without_edition_uses_route_altitudes(no_layers):
    f = _feature(_line(), list(np.linspace(1000, 1200, 101)))
    summary.summarize([f, None], 7)
    p = f["properties"]
    assert p["dplus_m"] == pytest.approx(200, abs=5) and p["dminus_m"] == 0
    assert 0.4 < p["duration"]["moving_h"] < 1 and p["sun"] is None


def test_unknown_altitudes_keep_dplus(no_layers):
    f = _feature(_line())
    summary.summarize([f], 7)
    assert f["properties"]["dplus_m"] == 999
    assert f["properties"]["duration"]["moving_h"] == pytest.approx(2 / 4.85, abs=0.02)   # a plat, faute de mieux
    assert f["properties"]["flat_km"] == pytest.approx(2, abs=0.01)
    from alpineroute.stages.control import _flat_text
    assert _flat_text(None, f) == "Altitude inconnue sur 2,0 km : durée et dénivelé sous-estimés."


def test_known_altitudes_say_nothing(no_layers):
    f = _feature(_line(), [1000.0] * 101)
    summary.summarize([f], 7)
    assert "flat_km" not in f["properties"]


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
    assert f["properties"]["duration"]["moving_h"] > 0 and "duration" not in still["properties"]


def test_range_by_activity():
    r = summary.duration_range(4.0, "hiking")
    assert r["moving_h"] < r["p25_h"] < r["p50_h"] < r["p75_h"] < r["p90_h"]
    alp = summary.duration_range(4.0, "alpinism")
    assert alp["p25_h"] > r["p50_h"] and alp["p90_h"] == 15.4
    high = summary.duration_range(4.0, "alpinism", hypoxia=0.1)
    assert high["p25_h"] == alp["p25_h"] and high["p50_h"] == alp["p50_h"] and high["p90_h"] > alp["p90_h"]


def test_altitude_only_counts_without_acclimatization(no_layers):
    def p90(z, ok):
        f = _feature(_line(), [z] * 101)
        summary.summarize([f], 7, "alpinism", ok)
        return f["properties"]["duration"]["p90_h"]
    assert p90(2000.0, False) == p90(2000.0, True) == p90(4000.0, True)
    assert p90(4500.0, False) / p90(4500.0, True) == pytest.approx(1.126, abs=0.01)


def test_daylight_without_edition(no_layers):
    f = _feature(_line())
    summary.summarize([f], 12)
    d = f["properties"]["daylight"]
    assert d["month"] == 12 and 7.5 < d["sunrise_h"] < 8.5 and 16.5 < d["sunset_h"] < 17.2


@pytest.mark.parametrize("km,up,down,moving_h", [
    (7.18, 858, 12, 2.0),       # eglise de Chamonix vers le Montenvers, calcul de l'app
    (6.0, 887, 86, 1.92),
])
def test_high_duration_of_a_hike_is_not_under_the_signpost_rule(km, up, down, moving_h):
    # DIN 33466 : 4 km/h, 300 m/h en montee, 500 en descente, la plus petite duree compte pour moitie, sans pause
    flat, climb = km / 4, up / 300 + down / 500
    assert summary.duration_range(moving_h)["p90_h"] >= max(flat, climb) + min(flat, climb) / 2


@pytest.mark.parametrize("profile", [0.0, 0.15])
def test_without_the_trail_layer_everything_counts_off_trail(profile):
    line = [[*l93_to_wgs84(1_001_000 + x, 6_542_000), 2000.0 + profile * x] for x in range(0, 3001, 100)]

    def hours(trails):
        with patch.object(summary, "nearby_trails", return_value=trails):
            f = {"geometry": {"coordinates": [list(c) for c in line]}, "properties": {}}
            summary.summarize([f], 7)
            return f["properties"]["duration"]["moving_h"], f["properties"].get("trails_unknown")
    empty = gpd.GeoDataFrame({"trail_class": []}, geometry=[], crs="EPSG:2154")
    (lost, told), (bare, quiet) = hours(None), hours(empty)
    assert lost == bare and told is True and quiet is None


def test_a_fast_walker_keeps_the_careful_duration():
    plain, fast, slow = (summary.duration_range(4.0, pace=p) for p in (1, 1.25, 0.8))
    assert fast["p50_h"] < plain["p50_h"] < slow["p50_h"]
    assert fast["p90_h"] == plain["p90_h"] < slow["p90_h"]
