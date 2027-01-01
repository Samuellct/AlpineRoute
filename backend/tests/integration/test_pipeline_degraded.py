# couches en panne + erreurs typees de l'API (exp C cas 1 et exp D)
# pas de reseau : MockTransport ou patchs

import json
import os

import geopandas as gpd
import httpx
import numpy as np
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

from alpineroute import pipeline
from alpineroute.stages import context
from alpineroute.utils import DownloadError
from tests._synth import as_dem, make_dem, write_tif, pipeline_patches, fake_req, mock_client_factory


@pytest.fixture
def dem_path(tmp_path):
    return write_tif(make_dem(), tmp_path / "dem.tif")


def _codes(result):
    return [w["code"] for w in result.get("warnings", [])]


def _cache_files(cache_dir):
    return os.listdir(cache_dir) if os.path.isdir(cache_dir) else []


# ---- exp D : couche optionnelle en panne ----

@pytest.mark.real_cost_cache
def test_landcover_down_warns_no_cache(dem_path, _no_cost_cache):
    with pipeline_patches(dem_path, get_landcover_cost=None), \
         patch("alpineroute.cost.landcover.load_worldcover_windowed",
               side_effect=DownloadError("WorldCover: boom")):
        r = pipeline.run_pipeline(fake_req())
    assert r["status"] == "ok"
    assert "landcover" in r["degraded_layers"]
    assert "layer_unavailable" in _codes(r)
    assert _cache_files(_no_cost_cache) == []


@pytest.mark.real_cost_cache
def test_landcover_back_is_used(dem_path, _no_cost_cache):
    # la panne ne doit pas se figer : au retour du service, le landcover compte
    with pipeline_patches(dem_path, get_landcover_cost=None), \
         patch("alpineroute.cost.landcover.load_worldcover_windowed",
               side_effect=DownloadError("WorldCover: boom")):
        lay1 = {}
        pipeline.run_pipeline(fake_req(), layers_out=lay1)
    c1 = lay1["cost"][0]
    x2 = np.full((50, 50), 2.0, dtype=np.float32)
    lay2 = {}
    with pipeline_patches(dem_path, get_landcover_cost={"return_value": x2}):
        r2 = pipeline.run_pipeline(fake_req(), layers_out=lay2)
    c2 = lay2["cost"][0]
    v = (c1 > 0) & (c1 != -9999)
    assert np.isclose((c2[v] / c1[v]).mean(), 2.0, rtol=1e-4)
    assert r2.get("degraded_layers", []) == []
    assert len(_cache_files(_no_cost_cache)) > 0


@pytest.mark.real_cost_cache
def test_trails_down_warns_no_cache(dem_path, _no_cost_cache):
    with pipeline_patches(dem_path, get_trail_cost=None), \
         patch("alpineroute.cost.trails.load_trails",
               side_effect=OSError("fichier illisible")):
        r = pipeline.run_pipeline(fake_req())
    assert "osm_trails" in r["degraded_layers"]
    assert "layer_unavailable" in _codes(r)
    assert _cache_files(_no_cost_cache) == []


@pytest.mark.real_cost_cache
def test_barriers_down_warns(dem_path, _no_cost_cache):
    with pipeline_patches(dem_path, get_barrier_masks=None), \
         patch("alpineroute.cost.barriers.load_barriers",
               side_effect=OSError("fichier illisible")):
        r = pipeline.run_pipeline(fake_req())
    assert "osm_barriers" in r["degraded_layers"]
    assert _cache_files(_no_cost_cache) == []


@pytest.mark.real_cost_cache
def test_glacier_data_missing_is_degraded(dem_path, _no_cost_cache):
    with pipeline_patches(dem_path, get_glacier_mask=None), \
         patch("alpineroute.cost.glacier.find_rgi_shapefiles", return_value=[]):
        r = pipeline.run_pipeline(fake_req())
    assert "glacier" in r["degraded_layers"]
    assert _cache_files(_no_cost_cache) == []


@pytest.mark.real_cost_cache
def test_no_glacier_in_bbox_is_not_degraded(dem_path, _no_cost_cache):
    empty = gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:2154")
    with pipeline_patches(dem_path, get_glacier_mask=None), \
         patch("alpineroute.cost.glacier.find_rgi_shapefiles", return_value=["rgi.shp"]), \
         patch("alpineroute.cost.glacier.load_and_clip_rgi", return_value=empty):
        r = pipeline.run_pipeline(fake_req())
    assert r.get("degraded_layers", []) == []
    assert "layer_unavailable" not in _codes(r)
    assert len(_cache_files(_no_cost_cache)) > 0


@pytest.mark.real_cost_cache
def test_missing_tile_warns_no_cache(dem_path, _no_cost_cache):
    holed = as_dem(dem_path)
    holed.missing = 1
    with pipeline_patches(get_dem={"return_value": holed}):
        r = pipeline.run_pipeline(fake_req())
    assert r["degraded_layers"] == ["relief"]
    assert "une partie du relief" in next(w["message"] for w in r["warnings"] if w["code"] == "layer_unavailable")
    assert _cache_files(_no_cost_cache) == []


def test_bridge_says_what_is_missing(dem_path):
    # detour repare par un pont : la couche en panne se disait partout sauf la
    from types import SimpleNamespace
    from alpineroute.routing import choice
    line = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[6.865, 45.865, 1000], [6.868, 45.868, 1010]]},
            "properties": {"distance_km": 0.4, "origins": ["osm", "osm"]}}
    terrain = SimpleNamespace(trail_cost=None, segments_loaded=False, glacier_mask=None, dem_res=1.0,
                              dem_info={"source": "lidar_hd"})

    def plan(ctx):
        ctx.degrade("osm_barriers")
        far = choice.Candidate("network", line["geometry"]["coordinates"], 9.0)
        return context.NetworkPlan(strategy="raster", valhalla_up=True, valhalla_result={"coords": []}, nets=[far], detour=True)
    with pipeline_patches(), patch.object(pipeline, "plan_network", plan), patch.object(pipeline, "course", return_value=None), \
         patch.object(pipeline, "_raster_bridges", return_value=(line, terrain)):
        r = pipeline.run_pipeline(fake_req())
    assert r["strategy"] == "hybrid_bridge" and r["degraded_layers"] == ["osm_barriers"]
    assert "layer_unavailable" in _codes(r)
    assert (r["dem_source"], r["dem_resolution_m"], r["coverage"]) == ("lidar_hd", 1.0, "full")


def _candidate(kind, hours, name="", barred=False, lat=45.866):
    from alpineroute.routing import choice
    line = [[6.865, 45.865, 1000], [6.8665, lat, 1005], [6.868, 45.868, 1010]]
    feature = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": line},
               "properties": {"distance_km": 0.4, "origins": ["gpx"] * 3}}
    done = {"status": "ok", "route": feature, "strategy": "gpx_hybrid", "layers_used": []}
    return choice.Candidate(kind, line, hours, name=name, barred=barred, finish=lambda: (done, [], []))


@pytest.mark.parametrize("lat, shown", [(45.8661, True), (46.3, False)])
def test_known_course_is_offered_under_its_name(dem_path, lat, shown):
    found = _candidate("gpx", 0.1, "Vallée Blanche", barred=True, lat=lat)
    with pipeline_patches(dem_path), patch.object(pipeline, "course", return_value=found):
        r = pipeline.run_pipeline(fake_req())
    assert r["status"] == "ok" and "variant_name" not in r["route"]["properties"]
    names = [f["properties"].get("variant_name") for f in r.get("routes") or []]
    assert ("Vallée Blanche" in names) is shown
    if shown:
        assert [f["properties"]["rank"] for f in r["routes"]] == list(range(1, len(r["routes"]) + 1))


def test_barred_course_alone_is_never_the_main_route(dem_path):
    from alpineroute.utils import RouteNotFoundError
    found = _candidate("gpx", 0.1, "Vallée Blanche", barred=True)
    with pipeline_patches(dem_path), patch.object(pipeline, "course", return_value=found), \
         patch.object(pipeline, "_raster_route", side_effect=RouteNotFoundError("rien")):
        r = pipeline.run_pipeline(fake_req())
    assert r["status"] == "out_of_profile" and r["route"] is None
    assert [v["reason"] for v in r["routes"][0]["properties"]["out_of_profile"]] == ["drawn"]


@pytest.mark.parametrize("walked", [True, False])
def test_a_face_comes_second_when_the_course_was_walked(dem_path, walked):
    from dataclasses import replace
    with pipeline_patches(dem_path):
        alone = pipeline.run_pipeline(fake_req())["route"]["geometry"]["coordinates"]
    hours = pipeline.moving_hours([alone])[0]
    found = replace(_candidate("gpx", 1.5 * hours, "Course", barred=True), walked=walked)
    with pipeline_patches(dem_path), patch.object(pipeline, "course", return_value=found), \
         patch.object(pipeline.check, "climb_m", return_value=200.0):
        r = pipeline.run_pipeline(fake_req())
    assert r["status"] == "ok"
    names = [f["properties"].get("variant_name") for f in r["routes"]]
    assert names == ([None, pipeline.STEEP_NAME] if walked else [None] * (len(names) - 1) + ["Course"])


@pytest.mark.parametrize("broken, layer", [("summarize", "summary"), ("near_a_trace", "gpx_graph")])
def test_silent_fallbacks_are_told(dem_path, broken, layer):
    with pipeline_patches(dem_path, **{broken: {"side_effect": RuntimeError("panne")}}):
        r = pipeline.run_pipeline(fake_req())
    assert layer in r["degraded_layers"]
    assert [c for c in _codes(r) if c == "layer_unavailable"] == ["layer_unavailable"]


def test_warnings_are_objects(dem_path):
    with pipeline_patches(dem_path, get_landcover_cost={"side_effect": RuntimeError("panne")}):
        r = pipeline.run_pipeline(fake_req())
    assert r["warnings"]
    for w in r["warnings"]:
        assert set(w) >= {"code", "message"}
        assert isinstance(w["message"], str) and w["message"]


# ---- exp C cas 1 : WFS en 400 -> erreur typee, pas d'URL interne ----

WFS_400 = ('<?xml version="1.0"?><ows:ExceptionReport><ows:Exception exceptionCode="InvalidParameterValue">'
           '<ows:ExceptionText>Unknown namespace [IGNF_MNT-LIDAR-HD]</ows:ExceptionText></ows:Exception></ows:ExceptionReport>')


@pytest.fixture
def api(tmp_db, tmp_path):
    import alpineroute.dem.download as dl
    from alpineroute.api.main import app
    from alpineroute.db.schema import init_db
    h = lambda r: httpx.Response(400, text=WFS_400, headers={"content-type": "application/xml"})
    with patch("alpineroute.api.main.DB_PATH", tmp_db), \
         patch("alpineroute.api.main.init_db", lambda: init_db(tmp_db)), \
         patch("alpineroute.api.main.reload_index", return_value={"routes": 0, "segments": 0, "skipped": 0}), \
         patch("alpineroute.api.main.valhalla_available", return_value=False), \
         patch.object(dl, "DEM_CACHE_DIR", str(tmp_path / "dem")), \
         patch.object(dl.httpx, "Client", mock_client_factory(h)), \
         pipeline_patches():
        with TestClient(app, base_url="http://localhost", raise_server_exceptions=False) as c:
            yield c


BODY = dict(start_lat=45.865, start_lon=6.865, end_lat=45.868, end_lon=6.868, save=False)


def test_pipeline_wfs_400_raises_download_error(tmp_path):
    import alpineroute.dem.download as dl
    h = lambda r: httpx.Response(400, text=WFS_400)
    with patch.object(dl, "DEM_CACHE_DIR", str(tmp_path / "dem")), \
         patch.object(dl.httpx, "Client", mock_client_factory(h)), pipeline_patches():
        with pytest.raises(DownloadError):
            pipeline.run_pipeline(fake_req())


def test_calculate_wfs_400_typed(api):
    r = api.post("/v1/calculate", json=BODY)
    assert r.status_code == 502
    data = r.json()
    assert data["code"] == "dem_unavailable"
    assert isinstance(data["detail"], str) and data["detail"]
    assert "geopf" not in r.text and "http" not in data["detail"]


def _sse_last(client, job_id):
    last = None
    with client.stream("GET", f"/v1/jobs/{job_id}/events") as s:
        for line in s.iter_lines():
            if line.startswith("data:"):
                last = json.loads(line[5:])
                if last.get("status") in ("completed", "error"):
                    break
    return last


def test_sse_wfs_400_typed(api):
    jid = api.post("/v1/jobs", json=BODY).json()["job_id"]
    last = _sse_last(api, jid)
    assert last["status"] == "error"
    assert last["code"] == "dem_unavailable"
    assert "geopf" not in last["message"] and "http" not in last["message"]


def test_unexpected_error_is_generic(api):
    with patch("alpineroute.api.main.run_pipeline", side_effect=RuntimeError("boom C:/interne/secret")):
        r = api.post("/v1/calculate", json=BODY)
        assert r.status_code == 500
        assert r.json()["code"] == "internal_error"
        assert "secret" not in r.text
        jid = api.post("/v1/jobs", json=BODY).json()["job_id"]
        last = _sse_last(api, jid)
    assert last["code"] == "internal_error"
    assert "secret" not in last["message"]


# ---- profil trop juste pour le terrain ----

def _ridge(tmp_path, deg):
    """Versant plat coupe d'une bande raide de 60 m qui barre toute la grille, 200 x 200 m."""
    from rasterio.transform import from_origin
    rise = np.zeros(200)
    rise[70:130] = np.tan(np.radians(deg))
    dem = np.broadcast_to((2000 + np.cumsum(rise)).reshape(-1, 1), (200, 200)).astype(np.float32).copy()
    return write_tif(dem, tmp_path / "ridge.tif", transform=from_origin(1001000.0, 6542000.0, 1.0, 1.0))


def _run_ridge(tmp_path, deg, **profile):
    from tests._synth import fake_w2p
    b = {"xmin": 1001000, "ymin": 6541800, "xmax": 1001200, "ymax": 6542000}
    w2p = fake_w2p((10, 100), (190, 100))
    calls = [0]

    def endpoints(*a):      # le calcul recommence hors profil : depart, arrivee, depart, arrivee
        calls[0] += 1
        return ((10, 100) if calls[0] % 2 else (190, 100)) + w2p(*a)[2:]
    with pipeline_patches(_ridge(tmp_path, deg), wgs84_to_pixel={"side_effect": endpoints},
                          compute_bbox={"return_value": {"bbox_l93": b, "bbox_wgs84": {}}}):
        return pipeline.run_pipeline(fake_req(profile=profile, save=True))


def test_no_route_in_profile_shows_flagged_alternative(tmp_path):
    r = _run_ridge(tmp_path, 50, max_grade=3)
    assert r["status"] == "out_of_profile" and r["route"] is None
    assert "saved_route_id" not in r
    p = r["routes"][0]["properties"]
    assert p["out_of_profile"][0]["reason"] == "slope" and p["out_of_profile"][0]["km"] == pytest.approx(0.06, abs=0.02)
    assert {"no_route_in_profile", "steep_passages"} <= set(_codes(r))
    assert r["decision"]["branch"] == "out_of_profile"


def test_alpinism_goes_through_and_says_so(tmp_path):
    r = _run_ridge(tmp_path, 50, max_grade=6, glacier=True, climbing=True, activity="alpinism")
    assert r["status"] == "ok"
    p = r["route"]["properties"]
    assert "out_of_profile" not in p
    assert len(p["steep_passages"]) == 1 and p["steep_passages"][0]["length_m"] == pytest.approx(60, abs=8)
    assert "steep_passages" in _codes(r)


def test_vertical_wall_is_no_route_for_anyone(tmp_path):
    from alpineroute.utils import RouteNotFoundError
    with pytest.raises(RouteNotFoundError):
        _run_ridge(tmp_path, 80, max_grade=6, climbing=True, activity="alpinism")
