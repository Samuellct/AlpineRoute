# critere d'ouverture : seuil humain, validite, echecs dangereux (falaise, pente au-dela du profil)

import numpy as np
import pytest
from rasterio.transform import from_origin

from bench import criteria, geo, human, metrics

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


# ---- ouverture d'un type de terrain ----

HUMAN = {"hors sentier": {"rate": 0.5, "ci95": [0.4, 0.6], "threshold": 0.3}}


def _measured(route, ref, mnt, cid):
    """Un couple evalue comme dans le banc, itineraire hors sentier."""
    lonlat = geo.to84(ref[[0, -1]])
    c = {"id": cid, "start_lonlat": list(lonlat[0]), "end_lonlat": list(lonlat[1])}
    z = mnt.z(route)
    props = {"distance_km": geo.length(route) / 1000, "dplus_m": geo.dplus_hyst(mnt.z(geo.densify(route, 5.0)), 5.0)}
    row = metrics.evaluate(route, z, props, c, ref, mnt, profile={"max_grade": 6, "glacier": True})
    return {"id": cid, "terrain": "hors sentier", "hors_profil": False, **row}


def test_human_track_opens_and_a_route_through_the_cliff_closes(cliff):
    ref = _line((100, 500), (480, 500), (480, 900))
    rows = [_measured(ref, ref, cliff, f"C{i}") for i in range(30)]
    s = criteria.strata_summary(rows, HUMAN)["hors sentier"]
    assert s["ouvrable"], s["raisons"]
    bad = _measured(_line((100, 500), (900, 500), (480, 900)), ref, cliff, "C30")
    s = criteria.strata_summary(rows + [bad], HUMAN)["hors sentier"]
    assert not s["ouvrable"] and s["dangereux"] == ["C30"]


def test_same_steep_ground_as_the_human_is_not_held_against_the_route(cliff):
    ref = _line((100, 500), (900, 500))
    row = _measured(ref, ref, cliff, "C1")
    assert row["dangereux"] and not criteria.worse_than_human(row)


def test_passes_outside_the_profile_are_counted_apart():
    rows = [{"id": str(i), "terrain": "hors sentier", "passe": True, "hors_profil": i < 10} for i in range(30)]
    s = criteria.strata_summary(rows, HUMAN)["hors sentier"]
    assert (s["passes"], s["passes_hors_profil"]) == (20, 10)


# ---- taux entre humains ----

def test_human_rate_from_first_to_last_common_point():
    a = _line((0, 500), (3000, 500), step=20.0)
    near, far = a + [0, 30], _line((0, 500), (1500, 1200), (3000, 500), step=20.0)
    got = human.measure([("a", a), ("near", near), ("far", far)], share=lambda xy: 0.5)
    assert got["hors sentier"][("a", "near")] == 1 and got["hors sentier"][("a", "far")] == 0
    assert got["sentier"] == {}


def test_two_copies_of_one_recording_are_not_two_humans():
    a = _line((0, 500), (3000, 500), step=20.0)
    assert not any(human.measure([("a", a), ("b", a + [0, 1])], share=lambda xy: 0.5).values())


def test_interval_draws_tracks_not_pairs():
    # une trace dans dix paires : l'intervalle ne se resserre pas comme avec dix mesures independantes
    star = human.interval({("x", str(i)): float(i % 2) for i in range(10)})
    apart = human.interval({(f"a{i}", f"b{i}"): float(i % 2) for i in range(10)})
    assert star["rate"] == apart["rate"] == 0.5
    assert star["ci95"][1] - star["ci95"][0] > 0.4
