# repli MNT explicite (exp C cas 2) : hors couverture Lidar -> Copernicus 30 m annonce

import os

import httpx
import numpy as np
import pytest
import rasterio
from unittest.mock import patch
from rasterio.transform import from_origin

import alpineroute.dem.download as dl
from alpineroute import pipeline
from tests._synth import (make_dem, write_tif, pipeline_patches, fake_req,
                          mock_client_factory, BBOX_L93)

EMPTY = {"type": "FeatureCollection", "features": []}


@pytest.fixture
def dem_cache(tmp_path):
    d = str(tmp_path / "dem")
    os.makedirs(d)
    with patch.object(dl, "DEM_CACHE_DIR", d):
        yield d


@pytest.fixture
def fake_copernicus(tmp_path):
    # tuile "Copernicus" synthetique, en L93 pour couvrir BBOX_L93 (build_mosaic reprojette)
    tile = write_tif(make_dem(100, 2800, 3200), tmp_path / "cop.tif",
                     from_origin(1000990.0, 6542010.0, 1.0, 1.0))
    with patch.object(dl, "download_copernicus_tile", return_value=tile) as m:
        yield m


def _wfs(handler_json):
    return patch.object(dl.httpx, "Client", mock_client_factory(lambda r: httpx.Response(200, json=handler_json)))


def _codes(r):
    return [w["code"] for w in r.get("warnings", [])]


def test_get_dem_empty_wfs_tags_copernicus(tmp_path, dem_cache, fake_copernicus):
    with _wfs(EMPTY):
        p = dl.get_dem(BBOX_L93, 1.0, cache_dir=str(tmp_path / "lidar"),
                       bbox_wgs84={"lon_min": 6.86, "lat_min": 45.86, "lon_max": 6.87, "lat_max": 45.87})
    assert dl.read_dem_source(p) == {"source": "copernicus_30m", "native_res_m": 30.0}
    assert "cop30" in os.path.basename(p)


def test_untagged_dem_source_unknown(tmp_path):
    p = write_tif(make_dem(), tmp_path / "x.tif")
    assert dl.read_dem_source(p) == {"source": "unknown", "native_res_m": None}


def test_pipeline_out_of_lidar_announces_copernicus(dem_cache, fake_copernicus):
    with _wfs(EMPTY), pipeline_patches():
        r = pipeline.run_pipeline(fake_req())
    assert fake_copernicus.called
    assert r["dem_source"] == "copernicus_30m"
    assert r["dem_resolution_m"] == 30
    assert r["route"]["properties"]["resolution_m"] == 30
    assert "dem_fallback" in _codes(r)


@pytest.mark.real_cost_cache
def test_cache_hit_keeps_dem_source(dem_cache, fake_copernicus, _no_cost_cache):
    with _wfs(EMPTY), pipeline_patches():
        pipeline.run_pipeline(fake_req())
    assert os.listdir(_no_cost_cache)
    with _wfs(EMPTY), pipeline_patches(), patch("alpineroute.pipeline.get_dem", side_effect=AssertionError("pas de DEM sur hit")):
        r = pipeline.run_pipeline(fake_req())
    assert r["dem_source"] == "copernicus_30m"
    assert "dem_fallback" in _codes(r)


def test_pipeline_lidar_source(tmp_path):
    p = write_tif(make_dem(), tmp_path / "lidar.tif", tags={"DEM_SOURCE": "lidar_hd", "DEM_NATIVE_RES_M": "0.5"})
    with pipeline_patches(p):
        r = pipeline.run_pipeline(fake_req(resolution=1.0))
    assert r["dem_source"] == "lidar_hd"
    assert r["dem_resolution_m"] == 1.0
    assert "dem_fallback" not in _codes(r)


def test_wfs_error_never_falls_back(dem_cache, fake_copernicus):
    from alpineroute.utils import DownloadError
    with patch.object(dl.httpx, "Client", mock_client_factory(lambda r: httpx.Response(503))), pipeline_patches():
        with pytest.raises(DownloadError):
            pipeline.run_pipeline(fake_req())
    assert not fake_copernicus.called
