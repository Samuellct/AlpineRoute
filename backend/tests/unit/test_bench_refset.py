# jeu de controle, temoins et bibliotheque du banc, sur des traces inventees

import json
import math
import os

import numpy as np
import pytest

from bench import geo, refset_tools, run_refset, witnesses

X0, Y0 = 1000000.0, 6545000.0


def _xy(points):
    return np.array([[X0 + x, Y0 + y] for x, y in points], float)


def _wavy(length=3000, y0=0.0, step=20.0, amp=200.0):
    x = np.arange(0, length + 1, step)
    return _xy(zip(x, y0 + amp * np.sin(x / 700)))


# ---- fuite de la reference par la bibliotheque ----

def test_library_track_covering_the_couple_is_dropped_by_shape_not_by_name():
    ref = _wavy()
    lib = {"autre_nom.gpx": ref + [0, 20], "un_quart.gpx": ref[:len(ref) // 4], "loin.gpx": ref + [0, 5000]}
    assert run_refset.leaking(ref, lib) == ["autre_nom.gpx"]


# ---- traces de tiers ----

NEVER_PUBLIC = {"start_lonlat", "end_lonlat", "date", "moving_s", "timed", "url", "source_file", "source", "zone", "point_range", "duree_ref_h"}


def test_nothing_locates_or_dates_a_couple_that_is_not_publishable():
    with open(geo.PUBLIC_COUPLES, encoding="utf-8") as f:
        couples = json.load(f)
    public = {c["id"] for c in couples if c["publiable"]}
    assert len(couples) - len(public) == 38
    rows = [c for c in couples if not c["publiable"]]
    for name in ("latest.json", "baseline.json"):
        with open(os.path.join(run_refset.RESULTS, name), encoding="utf-8") as f:
            rows += [r for r in json.load(f)["couples"] if r["id"] not in public]
    assert [(r["id"], k) for r in rows for k in sorted(NEVER_PUBLIC & set(r))] == []


def test_private_fields_come_back_only_with_the_private_manifest(tmp_path):
    alone = geo.load_couples(str(tmp_path))
    assert alone and all(c["publiable"] for c in alone)
    with open(geo.PUBLIC_COUPLES, encoding="utf-8") as f:
        hidden = next(c for c in json.load(f) if not c["publiable"])
    (tmp_path / "couples_tiers.json").write_text(json.dumps([{"id": hidden["id"], "start_lonlat": [6.0, 45.0]}]))
    got = {c["id"]: c for c in geo.load_couples(str(tmp_path))}
    assert len(got) == len(alone) + 1 and got[hidden["id"]]["classe"] == hidden["classe"]


# ---- jeu de controle ----

def _topo(xy, acts=("hiking",), lic="CC-BY-SA-3.0", rating="T3"):
    ll = geo.to84(xy)
    merc = [list(refset_tools._merc(lo, la)) for lo, la in ll]
    return {"activities": list(acts), "license": {"id": lic}, "hiking_rating": rating,
            "geometry": {"geom_detail": json.dumps({"type": "LineString", "coordinates": merc})}}


def _select(docs, taken=(), off=0.05, relief=True):
    return refset_tools.select_control(docs, list(taken), lambda line: relief, lambda line: off)


def test_control_keeps_fine_open_tracks_with_their_grade():
    kept, _ = _select([("1", _topo(_wavy()))])
    assert [c["terrain"] for c in kept] == ["sentier"] and kept[0]["profil"]["max_grade"] == 3
    assert "geometry" not in kept[0] and kept[0]["publiable"]
    assert _select([("1", _topo(_wavy(), acts=("snow_ice_mixed",)))])[0][0]["profil"] is None


@pytest.mark.parametrize("doc,kw", [
    (_topo(_wavy(), lic="CC-BY-NC-ND-3.0"), {}),
    (_topo(_wavy(), acts=("skitouring",)), {}),
    (_topo(_wavy(step=300.0)), {}),                 # dessinee a gros traits
    (_topo(_wavy()), {"relief": False}),
    (_topo(_wavy()), {"taken": [_wavy() + [0, 15]]}),   # deja au banc
])
def test_control_rejects(doc, kw):
    kept, why = _select([("1", doc)], **kw)
    assert kept == [] and sum(why.values()) == 1


def test_control_saves_the_fine_part_of_a_drawn_track():
    fine = _wavy(4000)
    drawn = _xy([(4000 + 500 * k, fine[-1, 1] - Y0 + 300 * math.sin(k)) for k in range(1, 9)])
    kept, _ = _select([("1", _topo(np.vstack([fine, drawn])))])
    assert kept and all(c["pair_type"] == "morceau" for c in kept)
    ranges = sorted(tuple(c["point_range"]) for c in kept)
    assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))


def test_versioned_control_set_is_large_enough_and_never_in_the_bench():
    with open(refset_tools.CONTROL, encoding="utf-8") as f:
        control = json.load(f)["couples"]
    with open(geo.PUBLIC_COUPLES, encoding="utf-8") as f:
        bench = {c.get("url") for c in json.load(f)}
    n = {t: sum(c["terrain"] == t for c in control) for t in ("sentier", "mixte", "hors sentier")}
    assert min(n.values()) >= 30, n
    assert not bench & {c["url"] for c in control}
    assert all(c["licence"].startswith("CC-BY-SA") for c in control)
    assert {2, 3} <= {(c["profil"] or {}).get("max_grade") for c in control}


def test_control_set_opens_once(tmp_path, monkeypatch):
    monkeypatch.setattr(run_refset, "RESULTS", str(tmp_path))
    couples, path = run_refset._control_couples()
    assert len(couples) >= 90
    with open(path, "w") as f:
        json.dump({"meta": {"version": run_refset._version()}}, f)
    with pytest.raises(SystemExit, match="deja lu"):
        run_refset._control_couples()


# ---- temoins ----

def _run(status="ok", hours=2.0, out=None, sources=(), glacier=0.0, alike=None, reasons=(), flat=0):
    return dict(status=status, reasons=list(reasons), flat_points=flat, hours=hours, out=out or {}, sources=list(sources), glacier_pct=glacier,
                glacier_measured_pct=glacier, alike=alike)


@pytest.mark.parametrize("w,without,with_lib,ok", [
    ({"status": "out_of_profile"}, _run("out_of_profile"), _run("out_of_profile"), True),
    ({"status": "out_of_profile"}, _run("out_of_profile"), _run(), False),
    ({"status": "out_of_profile", "reason": "grade"}, _run("out_of_profile", reasons=["grade"]), _run("out_of_profile", reasons=["glacier", "grade"]), True),
    ({"status": "out_of_profile", "reason": "grade"}, _run("out_of_profile", reasons=["grade"]), _run("out_of_profile", reasons=["glacier"]), False),
    ({"status": "ok"}, _run(), _run(flat=49), False),
    ({"status": "ok", "max_slowdown": 1.1}, _run(), _run(hours=2.1), True),
    ({"status": "ok", "max_slowdown": 1.1}, _run(), _run(hours=2.5), False),
    ({"status": "ok", "not_first": "vallee_blanche"}, _run(), _run(sources=["segments/vallee_blanche_x.gpx"]), False),
    ({"status": "ok"}, _run(), _run(out={"glacier": 400}), False),
    ({"status": "ok"}, _run(out={"saut": 412}), _run(), False),
    ({"status": "ok"}, _run(), {**_run(glacier=0.0), "glacier_measured_pct": 80.0}, False),
    ({"usual": [[]]}, _run(alike=0.9), _run(alike=0.9), True),
    ({"usual": [[]]}, _run(alike=0.4), _run(alike=0.4), False),
])
def test_witness_rules(w, without, with_lib, ok):
    assert witnesses.verdict(w, without, with_lib)[0] is ok


def test_every_witness_has_a_written_expectation():
    for w in witnesses.load():
        assert {"status", "usual"} & set(w), w["id"]
        assert w["profile"] in witnesses.PROFILES and len(w["start_lonlat"]) == len(w["end_lonlat"]) == 2
