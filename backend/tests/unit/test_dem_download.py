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


def test_mosaic_follows_the_bbox(dem_cache, big_tile):
    for bbox, shape in ((BBOX_A, (400, 500)), (BBOX_B, (200, 200))):
        dem, tr = dl.build_mosaic([big_tile], bbox, 10.0)
        assert dem.shape == shape and (tr.c, tr.f) == (bbox["xmin"], bbox["ymax"])
    assert os.listdir(dem_cache) == []      # rien sur le disque


# ---- dalle : le nom porte la resolution ----

def test_tile_name_depends_on_resolution(tmp_path):
    cache = str(tmp_path / "tiles")
    os.makedirs(cache)
    with patch.object(dl.httpx, "Client", mock_client_factory(_tile_handler(tmp_path))), \
         patch.object(dl.time, "sleep"):
        p5 = dl.download_tile(_first_feature(), cache, resolution=5.0)
        p1 = dl.download_tile(_first_feature(), cache, resolution=1.0)
    assert p5 != p1
    assert _shape(p5) == (200, 200)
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


# ---- couche IGNF_LIDAR-HD_METADONNEE:metadata ----
# fixture : vraie reponse WFS du 2026-12-22 sur l'emprise temoin (IGN, Etalab 2.0)

import json
from urllib.parse import parse_qs, urlparse

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "fixtures", "wfs_lidar_metadata_chamonix.json")
TEMOIN = {"xmin": 998386, "ymin": 6540644, "xmax": 1001264, "ymax": 6545233}


def _wfs_payload(dup=False):
    with open(FIXTURE, encoding="utf-8") as f:
        d = json.load(f)
    if dup:
        d["features"] = d["features"] + d["features"]
    return d


def test_discover_tiles_metadata_layer():
    seen = []
    h = lambda r: httpx.Response(200, json=_wfs_payload())
    with patch.object(dl.httpx, "Client", mock_client_factory(h, seen)):
        feats = dl.discover_tiles(TEMOIN)
    assert len(feats) == 24
    assert len({f["properties"]["coordonnees_nw"] for f in feats}) == 24
    q = seen[0].url.params
    assert q["TYPENAMES"] == "IGNF_LIDAR-HD_METADONNEE:metadata"
    # bbox retrecie : une dalle qui touche juste le bord ne doit pas revenir
    assert q["BBOX"] == "998387,6540645,1001263,6545232,EPSG:2154"


def test_discover_tiles_dedup():
    h = lambda r: httpx.Response(200, json=_wfs_payload(dup=True))
    with patch.object(dl.httpx, "Client", mock_client_factory(h)):
        feats = dl.discover_tiles(TEMOIN)
    assert len(feats) == 24


def _first_feature():
    return _wfs_payload()["features"][0]


@pytest.mark.parametrize("res,px", [(0.5, 2000), (1.0, 1000), (2.0, 500)])
def test_tile_url_from_url_mnt(res, px):
    url, w, h = dl._build_tile_url(_first_feature(), res)
    q = parse_qs(urlparse(url).query)
    assert (w, h) == (px, px)
    assert q["WIDTH"] == [str(px)] and q["HEIGHT"] == [str(px)]
    assert q["BBOX"] == ["997999.75,6543000.25,998999.75,6544000.25"]
    assert "MNT" in q["LAYERS"][0]


def _tile_handler(tmp_path, statuses=None):
    """Sert un GeoTIFF qui colle au BBOX/WIDTH/HEIGHT demande. statuses: codes a renvoyer d'abord."""
    statuses = list(statuses or [])

    def handler(request):
        if statuses:
            return httpx.Response(statuses.pop(0), text="slow down")
        q = request.url.params
        x0, y0, x1, y1 = [float(v) for v in q["BBOX"].split(",")]
        w, h = int(q["WIDTH"]), int(q["HEIGHT"])
        p = write_tif(np.full((h, w), 2500.0, dtype=np.float32), tmp_path / f"t_{x0}_{y0}_{w}.tif",
                      from_origin(x0, y1, (x1 - x0) / w, (y1 - y0) / h))
        with open(p, "rb") as f:
            return httpx.Response(200, content=f.read(), headers={"content-type": "image/geotiff"})
    return handler


def test_download_tile_name_and_retry_429(tmp_path):
    cache = str(tmp_path / "tiles")
    os.makedirs(cache)
    with patch.object(dl.httpx, "Client", mock_client_factory(_tile_handler(tmp_path, [429, 503]))), \
         patch.object(dl.time, "sleep"):
        p = dl.download_tile(_first_feature(), cache, resolution=1.0)
    assert p is not None
    assert os.path.basename(p) == "LHD_FXX_0998_6544_MNT_1.0m.tif"
    assert _shape(p) == (1000, 1000)


def test_get_dem_lidar_mosaic_half_meter(tmp_path, dem_cache):
    # 2 dalles voisines, emprise a cheval, mosaique 0,5 m
    feats = [f for f in _wfs_payload()["features"]
             if f["properties"]["coordonnees_nw"] in ("0999-6543", "1000-6543")]
    assert len(feats) == 2
    tiles = _tile_handler(tmp_path)

    def handler(request):
        if "wfs" in request.url.path:
            return httpx.Response(200, json={"type": "FeatureCollection", "features": feats})
        return tiles(request)

    bbox = {"xmin": 999500, "ymin": 6542200, "xmax": 1000500, "ymax": 6542800}
    with patch.object(dl.httpx, "Client", mock_client_factory(handler)), patch.object(dl.time, "sleep"):
        p = dl.get_dem(bbox, resolution=0.5, cache_dir=str(tmp_path / "lidar"))
    assert (p.source, p.missing, p.transform.a) == ("lidar_hd", 0, 0.5)
    assert p.dem.shape == (1200, 2000)
    assert (p.dem == 2500.0).mean() > 0.99
    assert not os.path.exists(os.path.join(dem_cache, "mosaic"))
    assert (p.absent, p.expected) == (0, 2)


def test_tiles_the_ign_does_not_have_are_counted(tmp_path, dem_cache):
    feats = [f for f in _wfs_payload()["features"] if f["properties"]["coordonnees_nw"] == "0999-6543"]
    tiles = _tile_handler(tmp_path)

    def handler(request):
        if "wfs" in request.url.path:
            return httpx.Response(200, json={"type": "FeatureCollection", "features": feats})
        return tiles(request)
    bbox = {"xmin": 999500, "ymin": 6542200, "xmax": 1000500, "ymax": 6542800}
    with patch.object(dl.httpx, "Client", mock_client_factory(handler)), patch.object(dl.time, "sleep"):
        p = dl.get_dem(bbox, resolution=1.0, cache_dir=str(tmp_path / "lidar"))
    assert (p.missing, p.absent, p.expected) == (0, 1, 2)


@pytest.mark.parametrize("bbox, n", [((999500, 6542200, 1000500, 6542800), 2), ((999000, 6542000, 1001000, 6544000), 4), ((999100, 6542100, 999900, 6542900), 1)])
def test_expected_tiles_under_the_area(bbox, n):
    assert dl.tiles_expected(dict(zip(("xmin", "ymin", "xmax", "ymax"), bbox))) == n


def test_discover_tiles_drops_neighbours_touching_edge():
    # le WFS renvoie aussi les dalles voisines (polygones WGS84) : 165 pour 121 en vrai
    base = _first_feature()
    feats = []
    for x in range(997, 1001):
        for y in range(6542, 6546):
            f = json.loads(json.dumps(base))
            f["properties"]["coordonnees_nw"] = f"{x:04d}-{y:04d}"
            feats.append(f)
    h = lambda r: httpx.Response(200, json={"type": "FeatureCollection", "features": feats})
    bbox = {"xmin": 998000, "ymin": 6542000, "xmax": 1000000, "ymax": 6544000}
    with patch.object(dl.httpx, "Client", mock_client_factory(h)):
        got = dl.discover_tiles(bbox)
    assert sorted(f["properties"]["coordonnees_nw"] for f in got) == [
        "0998-6543", "0998-6544", "0999-6543", "0999-6544"]
