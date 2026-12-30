# banc : controles de validite et origine des troncons, sur MNT synthetique (pas de reseau, pas de traces reelles)

import numpy as np
import pytest
from rasterio.transform import from_origin

from bench import geo, metrics

X0, Y0 = 1000000.0, 6545000.0


def _mnt(fn, size=1200):
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    # x en m vers l'est, y en m vers le sud depuis le coin NW
    return geo.Mnt(fn(xx, yy).astype(np.float32), from_origin(X0, Y0, 1.0, 1.0))


@pytest.fixture
def gentle():
    # plan a 10 % vers l'est, 2000 m au bord ouest
    return _mnt(lambda x, y: 2000 + 0.1 * x)


def _line(x0, y0, x1, y1, step=5.0):
    return geo.densify(np.array([[X0 + x0, Y0 - y0], [X0 + x1, Y0 - y1]]), step)


def _couple(route):
    lonlat = geo.to84(route[[0, -1]])
    return {"id": "REF-T", "classe": "rando",
            "start_lonlat": list(lonlat[0]), "end_lonlat": list(lonlat[1])}


def _z(route, mnt):
    return mnt.z(route)


def _inv(res, iid):
    return next(i for i in res if i["id"] == iid)


def _dplus(route, mnt):
    return geo.dplus_hyst(mnt.z(geo.densify(route, 5.0)), 5.0)


# ---- metriques ----

def test_same_line_passes(gentle):
    r = _line(100, 600, 1000, 600)
    s = metrics.similarity(r, r.copy())
    assert s["passe"] and s["frechet_m"] < 1


def test_offset_100m_fails(gentle):
    r = _line(100, 600, 1000, 600)
    s = metrics.similarity(r, r + [0, 100])
    assert not s["passe"]
    assert s["frechet_m"] == pytest.approx(100, abs=1)


def test_frechet_detects_backtrack():
    # meme corridor, mais un aller-retour : hausdorff petit, frechet grand
    a = _line(0, 0, 1000, 0)
    b = np.vstack([_line(0, 0, 1000, 0), _line(1000, 0, 0, 0), _line(0, 0, 1000, 0)])
    assert metrics.frechet_discrete(a, b) > 400


# ---- invariants ----

def test_clean_route_all_ok(gentle):
    r = _line(100, 600, 1000, 600)
    res = metrics.invariants(r, _z(r, gentle), {"dplus_m": _dplus(r, gentle)}, gentle, _couple(r),
                             glacier=lambda xy: np.zeros(len(xy), bool), profile={"glacier": False})
    assert all(i["ok"] is not False for i in res), res


def test_z_zero_fails_i3(gentle):
    r = _line(100, 600, 1000, 600)
    res = metrics.invariants(r, np.zeros(len(r)), {}, gentle, _couple(r))
    assert _inv(res, "I3")["ok"] is False
    assert _inv(res, "I3")["valeur"]["nulle"] == 1.0


def test_missing_z_fails_i3(gentle):
    r = _line(100, 600, 1000, 600)
    z = _z(r, gentle)
    z[10] = np.nan
    assert _inv(metrics.invariants(r, z, {}, gentle, _couple(r)), "I3")["ok"] is False


def test_gap_fails_i1(gentle):
    r = np.array([[X0 + 100, Y0 - 600], [X0 + 200, Y0 - 600]])
    assert _inv(metrics.invariants(r, _z(r, gentle), {}, gentle, _couple(r)), "I1")["ok"] is False


def test_far_endpoints_fail_i2(gentle):
    r = _line(100, 600, 1000, 600)
    c = _couple(r + [0, 300])
    assert _inv(metrics.invariants(r, _z(r, gentle), {}, gentle, c), "I2")["ok"] is False


def test_dplus_mismatch_fails_i4(gentle):
    r = _line(100, 600, 1000, 600)
    res = metrics.invariants(r, _z(r, gentle), {"dplus_m": _dplus(r, gentle) + 200}, gentle, _couple(r))
    assert _inv(res, "I4")["ok"] is False


def test_steep_slope_fails_i5():
    steep = _mnt(lambda x, y: 2000 + 1.5 * x)  # ~56 deg
    r = _line(100, 600, 400, 600)
    res = metrics.invariants(r, _z(r, steep), {}, steep, _couple(r))
    assert _inv(res, "I5")["ok"] is False


def _ice(xy):
    return np.ones(len(xy), bool)


def test_glacier_fails_only_on_a_route_given_as_in_profile(gentle):
    r = _line(100, 600, 1000, 600)

    def i6(**kw):
        return _inv(metrics.invariants(r, _z(r, gentle), {}, gentle, _couple(r), _ice, **kw), "I6")["ok"]
    assert i6(profile={"glacier": False}) is False
    assert i6(profile={"glacier": True}) is None
    assert i6(profile={"glacier": False}, main=False) is None       # alternative signalee
    assert i6(profile={"glacier": False}, clear=_ice) is True       # abords du depart


def test_announced_glacier_and_distance_are_measured_again(gentle):
    r = _line(100, 600, 1000, 600)
    res = metrics.invariants(r, _z(r, gentle), {"glacier_pct": 0, "distance_km": 1.8}, gentle, _couple(r), _ice,
                             profile={"glacier": True})
    assert _inv(res, "I8")["ok"] is False and _inv(res, "I9")["ok"] is False
    res = metrics.invariants(r, _z(r, gentle), {"glacier_pct": 100, "distance_km": 0.9}, gentle, _couple(r), _ice,
                             profile={"glacier": True})
    assert _inv(res, "I8")["ok"] and _inv(res, "I9")["ok"]


def test_detour_fails_i7(gentle):
    r = np.vstack([_line(100, 600, 100, 100), _line(100, 100, 300, 100), _line(300, 100, 300, 600)])
    c = _couple(np.array([r[0], r[-1]]))
    assert _inv(metrics.invariants(r, _z(r, gentle), {}, gentle, c), "I7")["ok"] is False


def test_straight_trail_segment_is_not_a_gap(gentle):
    r = np.array([[X0 + 100, Y0 - 600], [X0 + 200, Y0 - 600]])

    def i1(m):
        return _inv(metrics.invariants(r, _z(r, gentle), {}, gentle, _couple(r), trail_dist=lambda xy: np.full(len(xy), m)), "I1")["ok"]
    assert i1(5.0) is True
    assert i1(25.0) is False


# ---- origine des troncons ----

@pytest.mark.parametrize("origin,profile,ok", [
    ("offtrail", {"max_grade": 4}, False),
    ("osm", {"max_grade": 1}, True),            # sans cotation : permis
    ("osm_t4", {"max_grade": 4}, True),
    ("osm_t5", {"max_grade": 4}, False),        # sentier plus dur que le profil : pas d'exemption
    ("via_ferrata", {"max_grade": 6}, False),
    ("via_ferrata", {"max_grade": 6, "climbing": True}, True),
    ("gpx", {"max_grade": 4}, True),
])
def test_slope_exemption_follows_origin_and_profile(origin, profile, ok):
    steep = _mnt(lambda x, y: 2000 + 1.5 * x)
    r = _line(100, 600, 400, 600)
    res = metrics.invariants(r, _z(r, steep), {}, steep, _couple(r), profile=profile, origins=[origin] * len(r))
    assert _inv(res, "I5")["ok"] is ok


def test_beyond_profile_counts_metres_only_on_the_main_route(gentle):
    r = _line(100, 600, 1000, 600)
    o = ["osm"] * 100 + ["osm_t5"] * (len(r) - 100)
    kw = dict(profile={"max_grade": 4}, origins=o)
    res = _inv(metrics.invariants(r, _z(r, gentle), {}, gentle, _couple(r), **kw), "I10")
    assert res["ok"] is False and res["valeur"]["cotation"] == pytest.approx(405, abs=6)
    assert _inv(metrics.invariants(r, _z(r, gentle), {}, gentle, _couple(r), main=False, **kw), "I10")["ok"] is None
