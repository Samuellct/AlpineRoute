# banc : invariants I1-I7 et juge, sur MNT synthetique (pas de reseau, pas de traces reelles)

import copy

import numpy as np
import pytest
from rasterio.transform import from_origin

from bench import geo, metrics, judge
from bench.codehash import code_hash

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
    return geo.dplus_hyst(mnt.z(geo.densify(route, 5.0)))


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
                             glacier=lambda xy: np.zeros(len(xy), bool), no_glacier=True)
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


def test_glacier_only_fails_when_profile_excludes(gentle):
    r = _line(100, 600, 1000, 600)
    ice = lambda xy: np.ones(len(xy), bool)
    assert _inv(metrics.invariants(r, _z(r, gentle), {}, gentle, _couple(r), ice, True), "I6")["ok"] is False
    assert _inv(metrics.invariants(r, _z(r, gentle), {}, gentle, _couple(r), ice, False), "I6")["ok"] is None


def test_detour_fails_i7(gentle):
    r = np.vstack([_line(100, 600, 100, 100), _line(100, 100, 300, 100), _line(300, 100, 300, 600)])
    c = _couple(np.array([r[0], r[-1]]))
    assert _inv(metrics.invariants(r, _z(r, gentle), {}, gentle, c), "I7")["ok"] is False


# ---- juge ----

def _row(cid, frechet, passe=True, inv_fail=()):
    inv = [{"id": f"I{k}", "ok": f"I{k}" not in inv_fail, "valeur": None, "seuil": None} for k in range(1, 8)]
    return {"id": cid, "classe": "rando", "strategy": "network", "frechet_m": frechet,
            "precision_60m": 0.9 if passe else 0.3, "recall_60m": 0.9 if passe else 0.3,
            "passe": passe, "invariants": inv}


def _res(rows, **meta):
    m = {"date": "2026-12-23T00:00:00", "code_hash": code_hash(), "inject_z0": False}
    m.update(meta)
    return {"meta": m, "couples": rows}


@pytest.fixture
def base():
    return _res([_row(f"REF-{i:03d}", 100.0 + 20 * i, passe=i % 2 == 0) for i in range(1, 11)])


def test_judge_same_is_ok(base):
    fails, md = judge.judge(base, copy.deepcopy(base))
    assert fails == []
    assert "Banc de reference : OK" in md and "| rando | 10 |" in md


def test_judge_z0_regression_fails_on_i3(base):
    last = copy.deepcopy(base)
    for r in last["couples"]:
        next(i for i in r["invariants"] if i["id"] == "I3")["ok"] = False
    fails, _ = judge.judge(base, last)
    assert any("I3" in f for f in fails)


def test_judge_stale_measure_fails(base):
    fails, _ = judge.judge(base, _res(copy.deepcopy(base["couples"]), code_hash="0000"))
    assert any("perimee" in f for f in fails)


def test_judge_worse_frechet_fails(base):
    last = copy.deepcopy(base)
    for r in last["couples"]:
        r["frechet_m"] *= 1.3
    fails, _ = judge.judge(base, last)
    assert any("median" in f for f in fails) and any("Wilcoxon" in f for f in fails)


def test_judge_one_couple_blown_and_error(base):
    last = copy.deepcopy(base)
    last["couples"][0]["frechet_m"] = 500.0
    last["couples"][1] = {"id": "REF-002", "classe": "rando", "erreur": "RouteNotFoundError: x"}
    fails, _ = judge.judge(base, last)
    assert any("REF-001 Frechet" in f for f in fails)
    assert any("REF-002 ne calcule plus" in f for f in fails)


def test_judge_fewer_passes_fails(base):
    last = copy.deepcopy(base)
    last["couples"][1]["passe"] = False
    fails, _ = judge.judge(base, last)
    assert any("passes" in f for f in fails)


def test_judge_new_dangerous_fails_and_class_table(base):
    last = copy.deepcopy(base)
    last["couples"][2].update(dangereux=True, masque_m=40, falaise_m=8)
    fails, md = judge.judge(base, last)
    assert any("REF-003 devient dangereux" in f for f in fails)
    assert "| rando | 10 | 5 | 0.24 |" in md and "1 echec(s) dangereux" in md
