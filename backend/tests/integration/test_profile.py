# profil marcheur : plafond de cotation, via ferrata, glacier, alternative hors profil
# valhalla simule (pas de reseau)

from unittest.mock import patch

import geopandas as gpd
import pytest
from pydantic import ValidationError
from shapely.geometry import box

from alpineroute.api.models import RouteRequest, HikerProfile
from alpineroute.routing import profile as prof
from alpineroute.utils import wgs84_to_l93

T3 = {"max_grade": 3, "glacier": False, "climbing": False}

# forme simple : 4 sommets alignes, ~0.8 km par pas
COORDS = [(45.87, 6.88), (45.87, 6.89), (45.87, 6.90), (45.87, 6.91)]


def _edges(scales, way_ids=None):
    way_ids = way_ids or [100 + i for i in range(len(scales))]
    return [{"from_idx": i, "to_idx": i + 1, "sac_scale": s, "way_id": w, "length_km": 0.78}
            for i, (s, w) in enumerate(zip(scales, way_ids))]


def _vr(scales, way_ids=None, coords=COORDS):
    return {"coords": coords, "distance_km": 2.3, "duration_s": 3000,
            "edges": _edges(scales, way_ids), "elevations": [3000, 3100, 3200, 3300],
            "elevation_source": "valhalla", "maneuvers": [],
            "snap_start_m": 5.0, "snap_end_m": 5.0}


def _no_checks(coords):
    return set(), []


class TestModel:
    def test_default_profile_t2(self):
        req = RouteRequest(start_lat=45.9, start_lon=6.87, end_lat=45.93, end_lon=6.92)
        assert req.profile.max_grade == 2
        assert req.profile.glacier is False and req.profile.climbing is False

    def test_grade_out_of_range(self):
        with pytest.raises(ValidationError):
            HikerProfile(max_grade=7)

    def test_max_difficulty_mapping(self):
        assert prof.max_difficulty(T3) == 3
        assert prof.max_difficulty(HikerProfile(max_grade=6)) == 6
        assert prof.max_difficulty(None) == 4  # defaut prudent, plus 6


class TestViolations:
    def test_grade(self):
        v = prof.violations(COORDS, _edges([2, 6, 3]), T3)
        assert [x["reason"] for x in v] == ["grade"]
        assert prof.summarize(v) == [{"reason": "grade", "km": 0.78}]

    def test_via_ferrata_by_way_id(self):
        v = prof.violations(COORDS, _edges([2, 3, 3], [1, 42, 3]), T3, vf_ids={42})
        assert [x["reason"] for x in v] == ["via_ferrata"]

    def test_via_ferrata_allowed_with_climbing(self):
        p = {**T3, "climbing": True}
        assert prof.violations(COORDS, _edges([2, 3, 3], [1, 42, 3]), p, vf_ids={42}) == []

    def test_glacier(self):
        # glacier sous le milieu du 3e troncon (sommet idx 2)
        x, y = wgs84_to_l93(6.90, 45.87)
        gl = gpd.GeoDataFrame(geometry=[box(x - 50, y - 50, x + 50, y + 50)], crs="EPSG:2154")
        v = prof.violations(COORDS, _edges([2, 2, 2]), T3, glaciers=gl)
        # a cheval sur deux troncons : chacun compte sa part
        assert [(x["idx"], x["reason"]) for x in v] == [(1, "glacier"), (2, "glacier")]
        assert sum(x["km"] for x in v) == pytest.approx(0.1, abs=0.002)
        assert prof.violations(COORDS, _edges([2, 2, 2]), {**T3, "glacier": True}, glaciers=gl) == []


class TestRouteWithProfile:
    def test_no_route_in_profile(self):
        # P09 : seul passage en T6, rien en T3
        def route_fn(s, e, max_difficulty, exclude_locations=None):
            return _vr([5, 6, 6]) if max_difficulty == 6 else None
        r = prof.route_with_profile((0, 0), (1, 1), T3, route_fn, _no_checks)
        assert r["route"] is None
        assert r["free"] is not None
        assert {x["reason"] for x in r["free_viol"]} == {"grade"}

    def test_in_profile_route_plus_alternative(self):
        # P17 : T6 en libre, detour T3 en profil
        def route_fn(s, e, max_difficulty, exclude_locations=None):
            return _vr([4, 6, 5]) if max_difficulty == 6 else _vr([2, 3, 3])
        r = prof.route_with_profile((0, 0), (1, 1), T3, route_fn, _no_checks)
        assert max(e["sac_scale"] for e in r["route"]["edges"]) <= 3
        assert r["free"] is not None

    def test_free_already_in_profile(self):
        calls = []

        def route_fn(s, e, max_difficulty, exclude_locations=None):
            calls.append(max_difficulty)
            return _vr([1, 2, 2])
        r = prof.route_with_profile((0, 0), (1, 1), T3, route_fn, _no_checks)
        assert r["free"] is None and r["route"]["edges"][0]["sac_scale"] == 1
        assert calls == [6]  # un seul appel

    def test_via_ferrata_excluded_then_rerouted(self):
        seen = []

        def route_fn(s, e, max_difficulty, exclude_locations=None):
            seen.append(exclude_locations)
            if max_difficulty == 6 or not exclude_locations:
                return _vr([2, 3, 2], [1, 42, 3])  # via ferrata T3 au milieu
            return _vr([2, 3, 3], [1, 7, 3])
        r = prof.route_with_profile((0, 0), (1, 1), T3, route_fn, lambda c: ({42}, []))
        assert all(e["way_id"] != 42 for e in r["route"]["edges"])
        assert seen[-1] == [{"lat": 45.87, "lon": 6.89}]
        assert {x["reason"] for x in r["free_viol"]} == {"via_ferrata"}

    def test_still_out_after_reroutes_gives_no_route(self):
        def route_fn(s, e, max_difficulty, exclude_locations=None):
            return _vr([2, 3, 2], [1, 42, 3])
        r = prof.route_with_profile((0, 0), (1, 1), T3, route_fn, lambda c: ({42}, []))
        assert r["route"] is None

    def test_far_snap_is_not_a_route(self):
        # P09 en T3 : valhalla accroche 66 m de sentier a 1 km de l'arrivee
        def route_fn(s, e, max_difficulty, exclude_locations=None):
            if max_difficulty == 6:
                return _vr([5, 6, 6])
            return {**_vr([0, 0, 0]), "snap_end_m": 950.0}
        r = prof.route_with_profile((0, 0), (1, 1), T3, route_fn, _no_checks)
        assert r["route"] is None and r["free"] is not None

    def test_missing_edges_marked_unchecked(self):
        def route_fn(s, e, max_difficulty, exclude_locations=None):
            vr = _vr([2, 2, 2])
            vr["edges"] = None
            return vr
        r = prof.route_with_profile((0, 0), (1, 1), T3, route_fn, _no_checks)
        assert r["route"] is not None
        assert r["unchecked"] == ["grade", "via_ferrata"]
        # le glacier se lit sur la forme, meme sans troncons
        x, y = wgs84_to_l93(6.895, 45.87)
        gl = gpd.GeoDataFrame(geometry=[box(x - 50, y - 50, x + 50, y + 50)], crs="EPSG:2154")
        r = prof.route_with_profile((0, 0), (1, 1), T3, route_fn, lambda c: (set(), gl))
        assert r["route"] is None and {v["reason"] for v in r["free_viol"]} == {"glacier"}


class TestSacScaleSegments:
    def test_merge_and_km(self):
        segs = prof.sac_scale_segments(_edges([2, 2, 5]), COORDS)
        assert [s["sac_scale"] for s in segs] == [2, 5]
        assert segs[0]["from_km"] == 0 and segs[-1]["to_km"] == pytest.approx(2.34, abs=0.02)

    def test_offset(self):
        segs = prof.sac_scale_segments(_edges([3]), COORDS[:2], offset_km=1.0)
        assert segs[0]["from_km"] == 1.0

    def test_network_feature_has_segments(self):
        from alpineroute.routing.hybrid import valhalla_to_geojson_feature
        f = valhalla_to_geojson_feature(_vr([1, 2, 3]))
        assert [s["sac_scale"] for s in f["properties"]["sac_scale_segments"]] == [1, 2, 3]


def _req(**kw):
    d = dict(start_lat=45.87, start_lon=6.88, end_lat=45.87, end_lon=6.91, save=False,
             profile=T3)
    d.update(kw)
    return RouteRequest(**d)


@patch("alpineroute.stages.network_plan._profile_checker", return_value=_no_checks)
@patch("alpineroute.stages.network_plan.valhalla_available", return_value=True)
class TestPipelineProfile:
    def test_out_of_profile_glacier_pct(self, _va, _pc, no_glacier):
        from alpineroute import pipeline
        x, y = wgs84_to_l93(6.90, 45.87)
        gl = gpd.GeoDataFrame(geometry=[box(x - 50, y - 50, x + 50, y + 50)], crs="EPSG:2154")
        _pc.return_value = lambda c: (set(), gl)
        no_glacier.return_value = gl

        def fake(s, e, max_difficulty=None, exclude_locations=None, shortest=False):
            return _vr([2, 2, 2]) if max_difficulty == 6 else None
        with patch("alpineroute.stages.network_plan.valhalla_route", side_effect=fake):
            r = pipeline.run_pipeline(_req())
        alt = r["routes"][0]["properties"]
        # 100 m de glacier, pas le troncon entier
        assert alt["out_of_profile"] == [{"reason": "glacier", "km": 0.1}]
        assert alt["glacier_pct"] == pytest.approx(100 * 0.1 / 2.32, abs=0.2)

    def test_out_of_profile_alone(self, _va, _pc):
        from alpineroute import pipeline

        def fake(s, e, max_difficulty=None, exclude_locations=None, shortest=False):
            return _vr([5, 6, 6]) if max_difficulty == 6 else None
        with patch("alpineroute.stages.network_plan.valhalla_route", side_effect=fake), \
                patch("alpineroute.stages.network_plan.find_network_exit") as fx:
            r = pipeline.run_pipeline(_req())
        assert r["status"] == "out_of_profile" and r["route"] is None
        alt = r["routes"][0]
        assert alt["properties"]["out_of_profile"] == [{"reason": "grade", "km": 2.34}]
        assert alt["properties"]["out_of_profile"]
        assert [w["code"] for w in r["warnings"]] == ["no_route_in_profile", "trails_unknown", "protected_unknown", "snow_possible"]
        fx.assert_not_called()  # pas de bascule raster / hybride

    def test_network_with_flagged_alternative(self, _va, _pc):
        from alpineroute import pipeline

        def fake(s, e, max_difficulty=None, exclude_locations=None, shortest=False):
            return _vr([4, 6, 5]) if max_difficulty == 6 else _vr([2, 3, 3])
        with patch("alpineroute.stages.network_plan.valhalla_route", side_effect=fake):
            r = pipeline.run_pipeline(_req())
        assert r["status"] == "ok" and r["strategy"] == "network"
        main, alt = r["routes"]
        assert max(s["sac_scale"] for s in main["properties"]["sac_scale_segments"]) <= 3
        assert "out_of_profile" not in main["properties"]
        assert {x["reason"] for x in alt["properties"]["out_of_profile"]} == {"grade"}
        assert "out_of_profile_alternative" in [w["code"] for w in r["warnings"]]

    def test_profile_max_grade_reaches_hybrid_search(self, _va, _pc):
        from alpineroute import pipeline

        class _Stop(BaseException):
            pass
        # on coupe juste apres l'etape reseau (pas de MNT ni de telechargement)
        with patch("alpineroute.stages.network_plan.valhalla_route", return_value=None), \
                patch("alpineroute.stages.network_plan.find_network_exit", return_value=None) as fx, \
                patch("alpineroute.stages.network_plan.find_network_entry", return_value=None), \
                patch("alpineroute.stages.network_plan.route_via_gpx", return_value=[]), \
                patch("alpineroute.pipeline.compute_bbox", side_effect=_Stop):
            with pytest.raises(_Stop):
                pipeline.run_pipeline(_req())
        assert fx.call_args.kwargs["max_difficulty"] == 3


# ---- hors sentier : glacier bloque si le profil l'exclut ----

@pytest.mark.parametrize("profile,start,blocked", [
    ({"glacier": False}, (0, 0), True),
    ({"glacier": True}, (0, 0), False),
    ({"glacier": False}, (10, 15), True),    # on en part : seuls les abords s'ouvrent
    (None, (0, 0), False),
])
def test_raster_glacier_blocked_by_profile(profile, start, blocked):
    from types import SimpleNamespace
    import numpy as np
    from alpineroute.stages import surface as surface_stage
    gl = np.zeros((20, 20), bool)
    gl[8:12] = True
    cost = np.ones((20, 20))
    ctx = SimpleNamespace(free=False, resolution=5.0, profile=SimpleNamespace(**profile) if profile else None)
    surface_stage._block_glaciers(ctx, cost, gl, start, (19, 19))
    assert np.isinf(cost[10, 0]) == blocked
    assert start[0] == 0 or np.isfinite(cost[start])
    assert cost[0, 0] == 1
