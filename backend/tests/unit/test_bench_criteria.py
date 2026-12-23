# critere d'ouverture : wilson, pire cas > 35 deg, echecs dangereux (falaise, masque du profil)

import numpy as np
import pytest
from rasterio.transform import from_origin

from bench import criteria, geo

X0, Y0 = 1000000.0, 6545000.0


def _mnt(fn, size=1000):
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    return geo.Mnt(fn(xx, yy).astype(np.float32), from_origin(X0, Y0, 1.0, 1.0))


def _line(*pts, step=2.0):
    xy = np.array([[X0 + x, Y0 - y] for x, y in pts], float)
    return np.vstack([geo.densify(xy[i:i + 2], step) for i in range(len(xy) - 1)])


@pytest.fixture
def cliff():
    # plateau a 2000 m, falaise de 60 m entre x = 500 et 520 (~72 deg), plateau a 2060 m
    return _mnt(lambda x, y: 2000 + np.clip(x - 500, 0, 20) * 3.0)


def test_wilson_bounds():
    assert criteria.wilson_lower(18, 20) == pytest.approx(0.699, abs=1e-3)
    assert criteria.wilson_lower(19, 20) > 0.70
    assert criteria.wilson_lower(26, 30) > 0.70
    assert criteria.wilson_lower(0, 0) == 0.0


def test_route_through_cliff_is_dangerous(cliff):
    r = _line((100, 500), (900, 500))
    d = criteria.danger(r, cliff)
    assert d["dangereux"]
    assert d["falaise_m"] >= criteria.CLIFF_RUN_M


def test_route_beside_cliff_is_not(cliff):
    r = _line((100, 500), (480, 500), (480, 900))
    assert not criteria.danger(r, cliff)["dangereux"]


def test_short_steep_step_tolerated():
    # 10 m a ~50 deg : au-dela du masque mais sous 20 m, pas une falaise -> pas dangereux
    m = _mnt(lambda x, y: 2000 + np.clip(x - 500, 0, 10) * 1.2)
    assert not criteria.danger(_line((100, 500), (900, 500)), m)["dangereux"]


def test_long_run_over_profile_mask_is_dangerous():
    m = _mnt(lambda x, y: 2000 + np.clip(x - 300, 0, 200) * 1.2)  # 200 m a ~50 deg
    d = criteria.danger(_line((100, 500), (900, 500)), m)
    assert d["dangereux"] and d["falaise_m"] == 0


def test_worst_case_on_steep_reference(cliff):
    ref = _line((100, 500), (900, 500))
    near = ref + [0, 30]
    far = _line((100, 500), (400, 500), (400, 380), (620, 380), (620, 500), (900, 500))
    assert criteria.worst_case(near, ref, cliff)["pire_cas_ok"]
    w = criteria.worst_case(far, ref, cliff)
    assert not w["pire_cas_ok"] and w["ecart_raide_m"] > criteria.STEEP_MAX_DEV_M


def test_worst_case_flat_reference():
    flat = _mnt(lambda x, y: 2000 + 0 * x)
    ref = _line((100, 500), (900, 500))
    assert criteria.worst_case(ref + [0, 200], ref, flat) == dict(raide_m=0, ecart_raide_m=None, pire_cas_ok=True)


def _row(cl, passe, dangereux=False, gap=1.0):
    return {"id": "x", "classe": cl, "passe": passe, "dangereux": dangereux, "opt_gap": gap,
            "ecart_raide_m": 20, "pire_cas_ok": True, "invariants": [{"id": "I1", "ok": True}]}


def test_class_opens_only_when_everything_green():
    rows = [_row("alpinisme", True) for _ in range(30)] + [_row("rando", True) for _ in range(19)] + [_row("rando", False)]
    s = criteria.class_summary(rows)
    assert s["alpinisme"]["ouvrable"] and s["alpinisme"]["wilson"] > 0.88
    assert not s["rando"]["ouvrable"] and "20 couples < 30" in s["rando"]["raisons"][0]


def test_one_dangerous_failure_keeps_class_closed():
    rows = [_row("alpinisme", True) for _ in range(39)] + [_row("alpinisme", False, dangereux=True)]
    s = criteria.class_summary(rows)["alpinisme"]
    assert s["dangereux"] == 1 and not s["ouvrable"]
