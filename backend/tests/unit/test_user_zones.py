# zones personnelles : fermees ou signalees quel que soit le moyen
from unittest.mock import patch

import numpy as np
import pytest
import shapely
from rasterio.transform import from_origin

from alpineroute.stages import assembly, context, control, network_plan
from alpineroute.cost.zones import exclude_rings, rasterize_user_zones
from alpineroute.db.crud import save_zone
from alpineroute.routing import check, network, profile as prof
from tests.unit.test_check import _ctx, _feature, _gpx, _ll, _reasons, _relief, _result, ALPINE, CLEAR, T4, X0, Y0


def _zone(x0, x1, kind="forbidden", name="z", half=200):
    ring = [_ll(x, y)[::-1] for x, y in ((x0, -half), (x1, -half), (x1, half), (x0, half), (x0, -half))]
    return {"name": name, "zone_type": kind, "cost_multiplier": 50, "geojson": {"type": "Polygon", "coordinates": [ring]}}


def test_forbidden_is_a_wall_others_are_costly():
    tr = from_origin(X0, Y0 + 50, 5, 5)
    zones = [_zone(100, 200), _zone(300, 400, "crevasse")]
    g = rasterize_user_zones(zones, tr, (20, 120), walls=True)
    assert np.isinf(g[10, 30]) and g[10, 70] == 50 and g[10, 5] == 1
    assert rasterize_user_zones(zones, tr, (20, 120))[10, 30] == 50      # sans issue : cher, pas ferme


def test_rings_stay_under_the_valhalla_limit():
    big = _zone(0, 6000)
    assert exclude_rings([big], _ll(0), _ll(1000)) == []
    rings = exclude_rings([big, _zone(100, 200), _zone(100, 200, "serac")], _ll(0), _ll(1000))
    assert len(rings) == 1 and rings[0][0] == pytest.approx(_ll(100, -200)[::-1], abs=1e-6)


def test_network_goes_around_and_flags_the_straight_way(_isolated_db):
    save_zone(_isolated_db, _zone(400, 600))
    straight = [_ll(x) for x in range(0, 1001, 100)]
    around = [_ll(0), *[_ll(x, 400) for x in range(100, 1000, 100)], _ll(1000)]
    asked = []

    def route(a, b, max_difficulty=None, exclude_locations=None, exclude_polygons=None):
        asked.append(bool(exclude_polygons))
        c = around if exclude_polygons else straight
        return {"coords": c, "distance_km": 1, "duration_s": 900, "maneuvers": [], "snap_start_m": 0, "snap_end_m": 0,
                "edges": [{"from_idx": 0, "to_idx": len(c) - 1, "sac_scale": 1, "way_id": 1, "length_km": 1, "use": "path"}]}
    with patch.object(network_plan, "valhalla_route", route):
        r = network_plan._Router(_ctx(T4)).usual(_ll(0), _ll(1000))
    assert asked == [False, True] and r["route"]["coords"] is around
    assert [v["reason"] for v in r["free_viol"]] == ["zone"]
    assert r["free_viol"][0]["km"] == pytest.approx(0.2, abs=0.01)


def test_edges_catch_a_zone_too_big_for_valhalla():
    v = prof.violations([_ll(0), _ll(500), _ll(1000)],
                        [{"from_idx": 0, "to_idx": 1, "sac_scale": 1, "length_km": 0.5},
                         {"from_idx": 1, "to_idx": 2, "sac_scale": 1, "length_km": 0.5}], T4,
                        forbidden=shapely.box(X0 + 600, Y0 - 9000, X0 + 700, Y0 + 9000))
    assert [(x["idx"], x["reason"]) for x in v] == [(1, "zone")]


def test_polygons_reach_the_request():
    seen = {}

    def post(path, payload):
        seen.update(payload)
        raise network.httpx.ConnectError("stop")
    with patch.object(network.valhalla_client, "post", post), pytest.raises(network.ValhallaError):
        network.valhalla_route(_ll(0), _ll(1), exclude_polygons=[[[6, 45]]])
    assert seen["exclude_polygons"] == [[[6, 45]]]


def test_gpx_trace_through_a_forbidden_zone():
    area = shapely.box(X0 + 400, Y0 - 50, X0 + 600, Y0 + 50)
    with patch.object(check, "sample_line", _relief(10)), patch.object(check, "nearby_trails", return_value=None):
        r = check.trace_check(_gpx("T2"), T4, 4, CLEAR, area)
    assert r["reasons"] == [{"reason": "zone", "km": 0.2}]


@pytest.mark.parametrize("profile", [T4, ALPINE])
def test_bridge_or_raster_is_caught_at_the_end(_isolated_db, profile):
    save_zone(_isolated_db, _zone(400, 600))
    ctx = _ctx(profile)
    r = control._control(ctx, _result(_feature([0, 1000])))
    assert r["route"] is None and _reasons(r["routes"][0]) == ["zone"]
    assert "zone interdite" in ctx.warnings[0]["message"]


def test_reasons_are_read_again_after_the_control(_isolated_db):
    save_zone(_isolated_db, _zone(400, 600))
    ctx = _ctx(T4)
    f = _feature([0, 1000], out_of_profile=[{"reason": "slope", "km": 0.1}])
    r = assembly._raster_out_of_profile(ctx, _result(f))
    control._control(ctx, r)
    assert ctx.warnings[0]["message"].endswith("Itinéraire hors profil : pente trop raide, zone interdite.")


def test_network_exit_inside_a_forbidden_zone_is_ignored(_isolated_db):
    save_zone(_isolated_db, _zone(400, 600))
    with patch.multiple(network_plan, find_network_exit=lambda *a, **k: {"exit_point": _ll(500), "approach": None},
                        find_network_entry=lambda *a, **k: None, _walked_route=lambda *a: pytest.fail("zone interdite")):
        assert network_plan._hybrid_leg(_ctx(T4)) is None


def test_other_zones_only_warn(_isolated_db):
    save_zone(_isolated_db, _zone(400, 600, "serac", "Géant"))
    save_zone(_isolated_db, {**_zone(100, 200, "custom", "Éboulis"), "active": False})
    ctx = _ctx(T4)
    r = control._control(ctx, _result(_feature([0, 1000])))
    control._route_warnings(ctx, r)
    assert r["status"] == "ok"
    assert [w["message"] for w in ctx.warnings if w["code"] == "user_zone"] == ["Passe dans vos zones : Géant (sérac) sur 200 m."]


def test_broken_zone_is_skipped_but_said(_isolated_db):
    # saisies d'avant le controle a la creation
    save_zone(_isolated_db, {**_zone(0, 10, name="Vide"), "geojson": {"type": "Polygon", "coordinates": []}})
    save_zone(_isolated_db, {**_zone(0, 10, name="Nulle"), "cost_multiplier": 0})
    save_zone(_isolated_db, _zone(400, 600, name="Bonne"))
    ctx = _ctx(T4)
    assert [z["name"] for z in context._user_zones(ctx)] == ["Bonne"]
    context._user_zones(ctx)
    assert [w["code"] for w in ctx.warnings] == ["zone_skipped"]
    assert "Vide" in ctx.warnings[0]["message"] and "Nulle" in ctx.warnings[0]["message"]
