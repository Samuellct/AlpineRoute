# tests dem/download : mosaique, dalles, erreurs WFS (pas de reseau)

import os

import httpx
import numpy as np
import pytest
import rasterio
from unittest.mock import patch
from rasterio.transform import from_origin

import alpineroute.dem.download as dl
from alpineroute.utils import DownloadError
from tests._synth import make_dem, write_tif, mock_client_factory


@pytest.fixture
def dem_cache(tmp_path):
    d = str(tmp_path / "dem")
    os.makedirs(d)
    with patch.object(dl, "DEM_CACHE_DIR", d):
        yield d


@pytest.fixture
def big_tile(tmp_path):
    # dalle synthetique 6 x 4 km a 10 m, couvre les deux bbox
    return write_tif(make_dem(600, 2000, 3000), tmp_path / "tile.tif",
                     from_origin(1000000.0, 6546000.0, 10.0, 10.0))


BBOX_A = {"xmin": 1000000, "ymin": 6542000, "xmax": 1005000, "ymax": 6546000}
BBOX_B = {"xmin": 1000000, "ymin": 6542000, "xmax": 1002000, "ymax": 6544000}  # meme coin SW


def _shape(path):
    with rasterio.open(path) as ds:
        return ds.width, ds.height


# ---- exp B : mosaique nommee par l'emprise entiere ----

def test_mosaic_small_after_big(dem_cache, big_tile):
    dl.build_mosaic([big_tile], BBOX_A, 10.0)
    pb = dl.build_mosaic([big_tile], BBOX_B, 10.0)
    assert _shape(pb) == (200, 200)


def test_mosaic_big_after_small(dem_cache, big_tile):
    dl.build_mosaic([big_tile], BBOX_B, 10.0)
    pa = dl.build_mosaic([big_tile], BBOX_A, 10.0)
    assert _shape(pa) == (500, 400)


def test_mosaic_cache_reused_same_bbox(dem_cache, big_tile):
    p1 = dl.build_mosaic([big_tile], BBOX_B, 10.0)
    p2 = dl.build_mosaic([big_tile], BBOX_B, 10.0)
    assert p1 == p2


# ---- dalle : le nom porte la resolution ----

def _tiff_bytes(tmp_path, w, h):
    p = write_tif(np.full((h, w), 1500.0, dtype=np.float32), tmp_path / f"src_{w}.tif",
                  from_origin(1000000.0, 6544000.0, 1000.0 / w, 1000.0 / h))
    with open(p, "rb") as f:
        return f.read()


def test_tile_name_depends_on_resolution(tmp_path):
    feat = {"properties": {
        "name": "LHD_FXX_1000_6544_MNT",
        "url": "https://wmsr.example/ows?SERVICE=WMS&REQUEST=GetMap&BBOX=1000000,6543000,1001000,6544000&WIDTH=2000&HEIGHT=2000",
        "bbox": "1000000,6543000,1001000,6544000",
    }}
    payload = {}

    def handler(request):
        w = int(request.url.params["WIDTH"])
        return httpx.Response(200, content=payload.setdefault(w, _tiff_bytes(tmp_path, w, w)),
                              headers={"content-type": "image/geotiff"})

    cache = str(tmp_path / "tiles")
    os.makedirs(cache)
    with patch.object(dl.httpx, "Client", mock_client_factory(handler)), \
         patch.object(dl.time, "sleep"):
        p5 = dl.download_tile(feat, cache, resolution=5.0)
        p1 = dl.download_tile(feat, cache, resolution=1.0)
    assert p5 != p1
    assert _shape(p1) == (1000, 1000)


# ---- exp C cas 1 : WFS en 400 ----

WFS_400 = ('<?xml version="1.0"?><ows:ExceptionReport><ows:Exception exceptionCode="InvalidParameterValue">'
           '<ows:ExceptionText>Unknown namespace [IGNF_MNT-LIDAR-HD]</ows:ExceptionText></ows:Exception></ows:ExceptionReport>')


def test_discover_tiles_400_raises_download_error():
    h = lambda r: httpx.Response(400, text=WFS_400, headers={"content-type": "application/xml"})
    with patch.object(dl.httpx, "Client", mock_client_factory(h)):
        with pytest.raises(DownloadError) as ei:
            dl.discover_tiles({"xmin": 998386, "ymin": 6540644, "xmax": 1001264, "ymax": 6545233})
    assert ei.value.code == "dem_unavailable"
    assert "geopf" not in str(ei.value)


def test_discover_tiles_bad_json_raises_download_error():
    h = lambda r: httpx.Response(200, text="<html>maintenance</html>")
    with patch.object(dl.httpx, "Client", mock_client_factory(h)):
        with pytest.raises(DownloadError):
            dl.discover_tiles({"xmin": 998386, "ymin": 6540644, "xmax": 1001264, "ymax": 6545233})
