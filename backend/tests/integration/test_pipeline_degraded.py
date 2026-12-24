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
from alpineroute.utils import DownloadError
from tests._synth import make_dem, write_tif, pipeline_patches, fake_req, mock_client_factory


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
         patch("alpineroute.cost.trails.download_trails",
               side_effect=httpx.ConnectError("refused")):
        r = pipeline.run_pipeline(fake_req())
    assert "osm_trails" in r["degraded_layers"]
    assert "layer_unavailable" in _codes(r)
    assert _cache_files(_no_cost_cache) == []


@pytest.mark.real_cost_cache
def test_barriers_down_warns(dem_path, _no_cost_cache):
    with pipeline_patches(dem_path, get_barrier_masks=None), \
         patch("alpineroute.cost.barriers.download_barriers",
               side_effect=httpx.ConnectError("refused")):
        r = pipeline.run_pipeline(fake_req())
    assert "osm_barriers" in r["degraded_layers"]
    assert _cache_files(_no_cost_cache) == []


@pytest.mark.real_cost_cache
def test_radiation_down_warns(dem_path, _no_cost_cache):
    with pipeline_patches(dem_path, get_radiation_cost=None), \
         patch("alpineroute.cost.radiation.load_horizon_cache",
               side_effect=OSError("disque plein")):
        r = pipeline.run_pipeline(fake_req())
    assert "radiation" in r["degraded_layers"]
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


def test_warnings_are_objects(tmp_path):
    # mode isotrope sur forte pente -> warning {code, message}
    steep = np.broadcast_to(np.linspace(2000, 3500, 50).reshape(-1, 1), (50, 50)).astype(np.float32).copy()
    p = write_tif(steep, tmp_path / "steep.tif")
    with pipeline_patches(p):
        r = pipeline.run_pipeline(fake_req())
    if r.get("warnings"):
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
         patch.object(dl, "DEM_CACHE_DIR", str(tmp_path / "dem")), \
         patch.object(dl.httpx, "Client", mock_client_factory(h)), \
         pipeline_patches():
        with TestClient(app, raise_server_exceptions=False) as c:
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
    r = api.post("/calculate", json=BODY)
    assert r.status_code == 502
    data = r.json()
    assert data["code"] == "dem_unavailable"
    assert isinstance(data["detail"], str) and data["detail"]
    assert "geopf" not in r.text and "http" not in data["detail"]


def _sse_last(client, job_id):
    last = None
    with client.stream("GET", f"/progress/{job_id}") as s:
        for line in s.iter_lines():
            if line.startswith("data:"):
                last = json.loads(line[5:])
                if last.get("status") in ("completed", "error"):
                    break
    return last


def test_sse_wfs_400_typed(api):
    jid = api.post("/calculate-async", json=BODY).json()["job_id"]
    last = _sse_last(api, jid)
    assert last["status"] == "error"
    assert last["code"] == "dem_unavailable"
    assert "geopf" not in last["message"] and "http" not in last["message"]


def test_unexpected_error_is_generic(api):
    with patch("alpineroute.api.main.run_pipeline", side_effect=RuntimeError("boom C:/interne/secret")):
        r = api.post("/calculate", json=BODY)
        assert r.status_code == 500
        assert r.json()["code"] == "internal_error"
        assert "secret" not in r.text
        jid = api.post("/calculate-async", json=BODY).json()["job_id"]
        last = _sse_last(api, jid)
    assert last["code"] == "internal_error"
    assert "secret" not in last["message"]
