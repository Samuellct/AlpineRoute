# jonctions : du point demande au reseau a pied, sur relief synthetique, valhalla simule
from types import SimpleNamespace
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import LineString

from alpineroute import pipeline
from alpineroute.stages import context, network_plan
from alpineroute.api.models import HikerProfile, RouteRequest
from alpineroute.routing import engine, junction, summary
from alpineroute.routing.hybrid import with_access
from alpineroute.utils import haversine_km
from alpineroute.utils import l93_to_wgs84, wgs84_to_l93, wgs84_to_pixel

RES = 5.0
X0, Y0 = 1001000.0, 6542000.0


def _ll(x, y):
    lon, lat = l93_to_wgs84(x, y)
    return lat, lon


def _grid(point, walls=None, slope=0.0, n=401):
    """Relief plat de 2 km centre sur le point."""
    x, y = wgs84_to_l93(point[1], point[0])
    tr = from_origin(round(x) - n // 2 * RES, round(y) + n // 2 * RES, RES, RES)
    cost = np.ones((n, n), np.float32)
    rc = wgs84_to_pixel(*point, tr, cost.shape)[:2]
    if walls is not None:
        cost[walls(rc)] = np.inf
    terrain = SimpleNamespace(dem=np.full((n, n), 2000, np.float32), transform=tr, dem_res=RES,
                              on_trail=None, segment_cells=None, ferrata=None,
                              slope=np.full((n, n), slope, np.float32), glacier_mask=None)
    return context.RasterPass(terrain, cost, rc, rc, RES)


def test_flood_matches_shortest_path_both_ways():
    rng = np.random.default_rng(3)
    dem = np.cumsum(rng.normal(0, 1.5, (30, 40)), axis=0).astype(np.float32)
    mult = rng.uniform(0.5, 4, dem.shape).astype(np.float32)
    mult[rng.random(dem.shape) < 0.1] = np.inf
    a, b = (2, 3), (27, 35)
    mult[a] = mult[b] = 1
    go, came = engine.flood(dem, mult, a, RES)
    back, came_back = engine.flood(dem, mult, a, RES, backward=True)
    assert go[b] == pytest.approx(engine.shortest_path(dem, mult, a, b, RES)[0], rel=1e-5)
    assert back[b] == pytest.approx(engine.shortest_path(dem, mult, b, a, RES)[0], rel=1e-5)
    assert abs(go[b] - back[b]) > 1        # monter et descendre ne durent pas pareil
    p, q = engine.path_to(came, b), engine.path_to(came_back, b, backward=True)
    assert tuple(p[0]) == a and tuple(p[-1]) == b
    assert tuple(q[0]) == b and tuple(q[-1]) == a


def _located(points):
    return [{"edges": [{"correlated_lat": la, "correlated_lon": lo} for la, lo in points]}]


def test_hooks_sorted_by_walking_time_and_walled_ones_dropped():
    here = _ll(X0, Y0)
    near, far, behind = _ll(X0 + 100, Y0), _ll(X0, Y0 + 300), _ll(X0 - 400, Y0)
    r = junction.reach(here, _grid(here, lambda rc: np.s_[:, rc[1] - 40]))
    with patch.object(junction, "valhalla_locate", return_value=_located([far, behind, near])):
        assert [p for p, _ in junction.hooks(r, 4)] == [near, far]
        assert len(junction.hooks(r, 4, k=1)) == 1


def test_best_pair_is_not_the_nearest_hook():
    a, b = _ll(X0, Y0), _ll(X0 + 5000, Y0)
    near, good, end = _ll(X0 + 50, Y0), _ll(X0 + 200, Y0), _ll(X0 + 4900, Y0)
    ra, rb = junction.reach(a, _grid(a)), junction.reach(b, _grid(b), backward=True)
    with patch.object(junction, "valhalla_locate", side_effect=[_located([near, good]), _located([end])]), \
         patch.object(junction, "valhalla_matrix", return_value=np.array([[9000.0], [3000.0]])):
        assert junction.best_pairs(ra, rb, 4) == [(good, end), (near, end)]


def test_no_hook_no_matrix():
    a = _ll(X0, Y0)
    r = junction.reach(a, _grid(a))
    with patch.object(junction, "valhalla_locate", return_value=None), \
         patch.object(junction, "valhalla_matrix") as matrix:
        assert junction.best_pairs(r, r, 4) == []
        matrix.assert_not_called()


def _leg(coords, km=0.1, off=100, passages=()):
    return {"coords": coords, "elevations": [1.0] * len(coords), "distance_km": km, "duration_s": 60,
            "glacier_km": 0, "passages": list(passages), "off_m": off, "beyond_m": 0}


def test_with_access_shifts_indices_and_km():
    vr = {"coords": [(45.1, 6), (45.2, 6)], "elevations": [5, 6], "distance_km": 10, "duration_s": 3600,
          "edges": [{"from_idx": 0, "to_idx": 1, "sac_scale": 2}],
          "maneuvers": [{"begin_shape_index": 0, "end_shape_index": 1, "length_km": 10}]}
    steep = {"from_km": 0.0, "to_km": 0.05, "length_m": 50, "max_deg": 50, "on_trail": False, "very_steep": [[0, 0.01]]}
    out = with_access(vr, _leg([(45, 6), (45.05, 6), (45.1, 6)]), _leg([(45.2, 6), (45.21, 6)], passages=[steep]))
    assert out["edges"][0]["from_idx"] == 3 and out["maneuvers"][0]["end_shape_index"] == 4
    assert out["distance_km"] == pytest.approx(10.2) and out["access_m"] == 200
    assert out["passages"][0]["from_km"] == pytest.approx(10.1) and out["passages"][0]["very_steep"] == [[10.1, 10.11]]
    assert len(out["coords"]) == len(out["elevations"]) == 7


# --- dans le pipeline ---

A, B = _ll(X0, Y0), _ll(X0 + 4000, Y0)
HOOK_A, HOOK_B = _ll(X0 + 300, Y0), _ll(X0 + 3850, Y0)


def _net(a, b):
    n = 60
    pts = [(a[0] + (b[0] - a[0]) * i / (n - 1), a[1] + (b[1] - a[1]) * i / (n - 1)) for i in range(n)]
    return {"coords": pts, "elevations": [2000.0] * n, "distance_km": haversine_km(*a, *b), "duration_s": 2000,
            "edges": [{"from_idx": 0, "to_idx": n - 1, "sac_scale": 1, "way_id": 1, "length_km": 3}],
            "maneuvers": [], "snap_start_m": 0.0, "snap_end_m": 0.0}


def _run(grid, profile=None):
    req = RouteRequest(start_lat=A[0], start_lon=A[1], end_lat=B[0], end_lon=B[1], save=False,
                       profile=profile or HikerProfile())
    with patch.multiple(network_plan, has_terrain=lambda b: True, clamp_bbox=lambda b, *a: b, _refine=lambda *a: None,
                        raster_pass=lambda ctx, b, res, s, e: grid(ctx, s), valhalla_available=lambda: True,
                        valhalla_route=lambda a, b, **k: _net(a, b), _profile_checker=lambda p: lambda c: (set(), []),
                        ), \
         patch.object(junction, "valhalla_locate", side_effect=lambda p, **k: _located([HOOK_A if p == A else HOOK_B])), \
         patch.object(junction, "valhalla_matrix", return_value=np.array([[2000.0]])):
        return pipeline.run_pipeline(req)


def test_route_goes_all_the_way_without_a_jump():
    r = _run(lambda ctx, p: _grid(p))
    c = np.array([p[:2] for p in r["route"]["geometry"]["coordinates"]])
    assert r["strategy"] == "network" and r["snap_start_m"] == 0
    assert c[0] == pytest.approx(A[::-1], abs=1e-5) and c[-1] == pytest.approx(B[::-1], abs=1e-5)
    xy = np.c_[wgs84_to_l93(c[:, 0], c[:, 1])]
    step = np.hypot(*np.diff(xy, axis=0).T)
    walked = (xy[1:, 0] < X0 + 299) | (xy[:-1, 0] > X0 + 3851)
    assert step[walked].max() < 25
    assert r["route"]["properties"]["distance_km"] == pytest.approx(4.0, abs=0.05)


def test_route_that_misses_the_hook_is_not_joined_by_a_straight_line(monkeypatch):
    # troncon exclu : valhalla accroche l'arrivee 400 m plus loin
    far = _ll(X0 + 3450, Y0)
    real = _net
    monkeypatch.setitem(globals(), "_net", lambda a, b: {**real(a, far), "snap_end_m": 400.0})
    r = _run(lambda ctx, p: _grid(p))
    for f in r.get("routes") or [r["route"]]:
        c = np.array([p[:2] for p in f["geometry"]["coordinates"]])
        assert np.hypot(*np.diff(np.c_[wgs84_to_l93(c[:, 0], c[:, 1])], axis=0).T).max() < 100


def _closed_in_profile(ctx, p):
    # enferme sur 10 cellules, sauf raccord libre
    ring = None if ctx.free else (lambda rc: np.s_[rc[0] - 10:rc[0] + 11, [rc[1] - 10, rc[1] + 10]])
    g = _grid(p, ring, slope=42.0 if p == A else 0.0)
    if ring:
        g.cost[[g.start_rc[0] - 10, g.start_rc[0] + 10], g.start_rc[1] - 10:g.start_rc[1] + 11] = np.inf
    return g


def test_access_beyond_the_profile_makes_the_route_out_of_profile():
    r = _run(_closed_in_profile)       # 300 m a 42 deg pour un profil T2 (30 deg)
    assert r["status"] == "out_of_profile" and r["route"] is None
    assert [x["reason"] for x in r["routes"][0]["properties"]["out_of_profile"]] == ["slope"]


def test_short_steep_access_is_only_signalled():
    with patch.object(network_plan, "JUNCTION_STEEP_MAX_M", 400):
        r = _run(_closed_in_profile)
    assert r["status"] == "ok"
    assert "access_beyond_profile" in [w["code"] for w in r["warnings"]]


def test_without_local_terrain_the_gap_is_said():
    req = RouteRequest(start_lat=A[0], start_lon=A[1], end_lat=B[0], end_lon=B[1], save=False)
    vr = {**_net(HOOK_A, HOOK_B), "snap_start_m": 300.0}
    with patch.multiple(network_plan, valhalla_available=lambda: True, valhalla_route=lambda a, b, **k: vr,
                        _profile_checker=lambda p: lambda c: (set(), [])):
        r = pipeline.run_pipeline(req)
    w = [w for w in r["warnings"] if w["code"] == "access_not_traced"]
    assert len(w) == 1 and "300 m" in w[0]["message"]


def _holds(net_km, activity, trails_at=None):
    """Reseau de net_km contre 1 km de grille plate, un sentier a trails_at m du trace."""
    g = _grid(A)
    r, c = g.start_rc
    path = np.c_[np.full(200, r), np.arange(c, c + 200)]
    req = RouteRequest(start_lat=A[0], start_lon=A[1], end_lat=B[0], end_lon=B[1], save=False)
    ctx = context.Ctx(req=req, start=A, end=B, profile=HikerProfile(activity=activity), max_diff=4,
                       progress=context.ProgressReporter())
    gdf = None if trails_at is None else gpd.GeoDataFrame(
        {"trail_class": ["trail_t1t2"]}, geometry=[LineString([(X0 - 100, Y0 + trails_at), (X0 + 1200, Y0 + trails_at)])])
    with patch.object(summary, "get_trail_gdf", return_value=gdf):
        plan = context.NetworkPlan(valhalla_result=_net(A, _ll(X0 + 1000 * net_km, Y0)))
        return pipeline._network_holds(ctx, plan, g, path)


@pytest.mark.parametrize("net_km, kept", [(1.0, True), (1.6, True), (3.0, False)])
def test_hikers_stay_on_trails_unless_twice_as_long(net_km, kept):
    assert _holds(net_km, "hiking") is kept


@pytest.mark.parametrize("net_km, trails_at, kept", [(1.0, None, True), (1.6, None, False), (1.6, 150, True), (1.6, 400, False)])
def test_climbers_leave_trails_only_where_there_are_none(net_km, trails_at, kept):
    assert _holds(net_km, "alpinism", trails_at) is kept


def _gpx(minutes):
    """Trace GPX qui part de A et finit en B, plus ou moins longue."""
    far = _ll(X0 + 2000, Y0 + 50 * minutes)
    return {"gpx_coords": [(*A, 2000), (*far, 2000), (*B, 2000)], "coverage": "full", "distance_km": 4, "dplus_m": 0,
            "dminus_m": 0, "gpx_sources": ["t.gpx"], "entry_portal": {"gpx_coords": A, "osm_coords": A},
            "exit_portal": {"gpx_coords": B, "osm_coords": B}}


@pytest.mark.parametrize("minutes, kept", [(0, True), (100, False)])
def test_gpx_only_if_faster_than_network(minutes, kept):
    req = RouteRequest(start_lat=A[0], start_lon=A[1], end_lat=B[0], end_lon=B[1], save=False)
    ctx = context.Ctx(req=req, start=A, end=B, profile=None, max_diff=4, progress=context.ProgressReporter())
    net = _net(A, _ll(X0 + 5000, Y0))
    plan = context.NetworkPlan(strategy="raster", valhalla_up=True, valhalla_result=net, network=net, gpx_result=_gpx(minutes))
    done = network_plan._gpx_done(ctx, None, plan.gpx_result, None)
    out = network_plan._gpx_or_network(ctx, plan, done)
    assert (out is done) is kept
    assert (plan.gpx_result is not None) is kept
