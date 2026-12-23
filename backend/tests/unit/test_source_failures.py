# pannes de source simulees (MockTransport) : WFS, WMS-R, Copernicus, Overpass
# + le reseau interdit lui-meme. Les contrats reels sont dans tests/contract (sonde du lundi).

import os

import httpx
import numpy as np
import pytest
import rasterio
from unittest.mock import patch
from pytest_socket import SocketConnectBlockedError
from rasterio.transform import from_origin

import alpineroute.dem.download as dl
import alpineroute.cost.trails as trails
import alpineroute.cost.barriers as barriers
from alpineroute.config import OVERPASS_URLS
from alpineroute.utils import DownloadError
from tests._synth import make_dem, write_tif, mock_client_factory, mock_post

BBOX = {"xmin": 1001000, "ymin": 6543000, "xmax": 1002000, "ymax": 6544000}
WGS = {"lon_min": 6.86, "lat_min": 45.86, "lon_max": 6.87, "lat_max": 45.87}
URL_MNT = ("https://data.geopf.fr/wms-r?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap"
           "&LAYERS=IGNF_LIDAR-HD_MNT_ELEV.SQL&CRS=EPSG:2154&FORMAT=image/geotiff"
           "&BBOX=1000999.75,6542999.75,1001999.75,6543999.75&WIDTH=2000&HEIGHT=2000")
FEAT = {"type": "Feature", "properties": {"coordonnees_nw": "1001-6544", "url_mnt": URL_MNT}}


@pytest.fixture(autouse=True)
def _no_sleep():
    with patch.object(dl.time, "sleep"), patch.object(trails.time, "sleep"), \
         patch.object(barriers.time, "sleep"):
        yield


@pytest.fixture
def dem_cache(tmp_path):
    d = str(tmp_path / "dem")
    os.makedirs(d)
    with patch.object(dl, "DEM_CACHE_DIR", d):
        yield d


def _tif_bytes(tmp_path, w=50, h=50, value=2500.0, name="srv.tif"):
    p = write_tif(np.full((h, w), value, dtype=np.float32), tmp_path / name,
                  from_origin(1000999.75, 6543999.75, 1000 / w, 1000 / h))
    with open(p, "rb") as f:
        return f.read()


def _tiff_resp(content):
    return httpx.Response(200, content=content, headers={"content-type": "image/geotiff"})


def _client(handler, seen=None):
    return patch.object(dl.httpx, "Client", mock_client_factory(handler, seen))


# ---- reseau interdit ----

def test_unmocked_call_is_blocked():
    # ip de doc (TEST-NET-1) : pas de dns, la garde du conftest doit couper la connexion
    with pytest.raises(SocketConnectBlockedError):
        httpx.get("http://192.0.2.1/", timeout=2)


# ---- WFS : jamais de repli silencieux sur une panne ----

def _raise(exc):
    def h(request):
        raise exc
    return h


@pytest.mark.parametrize("handler", [
    lambda r: httpx.Response(400, text="<ows:ExceptionReport/>"),
    lambda r: httpx.Response(503, text="maintenance"),
    lambda r: httpx.Response(200, text="<html>pas du json</html>"),
    _raise(httpx.ConnectTimeout("timeout")),
], ids=["400", "503", "illisible", "timeout"])
def test_wfs_failure_typed_no_fallback(dem_cache, handler):
    with _client(handler), patch.object(dl, "get_dem_copernicus") as cop:
        with pytest.raises(DownloadError) as e:
            dl.get_dem(BBOX, resolution=1.0, bbox_wgs84=WGS)
    assert e.value.code == "dem_unavailable"
    assert "WFS Lidar HD" in str(e.value)
    cop.assert_not_called()


def test_wfs_empty_without_wgs84_raises(dem_cache):
    with _client(lambda r: httpx.Response(200, json={"features": []})):
        with pytest.raises(DownloadError, match="Aucune dalle IGN"):
            dl.get_dem(BBOX, resolution=1.0)


def test_wfs_skips_features_without_key():
    payload = {"features": [{"properties": {}}, FEAT]}
    with _client(lambda r: httpx.Response(200, json=payload)):
        assert dl.discover_tiles(BBOX) == [FEAT]


def test_tile_intersects_bad_nw_is_kept():
    assert dl._tile_intersects("pas-une-dalle", BBOX)
    assert dl._tile_intersects(None, BBOX)


# ---- WMS-R ----

def test_tile_url_without_bbox_falls_back_to_1km():
    f = {"properties": {"coordonnees_nw": "1001-6544",
                        "url_mnt": "https://data.geopf.fr/wms-r?SERVICE=WMS&LAYERS=x"}}
    _, w, h = dl._build_tile_url(f, 2.0)
    assert (w, h) == (500, 500)


def test_tile_without_name_or_url_is_skipped(tmp_path):
    assert dl.download_tile({"properties": {"url_mnt": URL_MNT}}, str(tmp_path)) is None
    assert dl.download_tile({"properties": {"coordonnees_nw": "1001-6544"}}, str(tmp_path)) is None


def test_tile_always_503_gives_none(tmp_path):
    seen = []
    with _client(lambda r: httpx.Response(503, headers={"retry-after": "abc"}), seen):
        assert dl.download_tile(FEAT, str(tmp_path), resolution=20.0) is None
    assert len(seen) == dl.MAX_RETRIES


def test_tile_html_instead_of_tiff_gives_none(tmp_path):
    h = lambda r: httpx.Response(200, text="<html>erreur</html>", headers={"content-type": "text/html"})
    with _client(h):
        assert dl.download_tile(FEAT, str(tmp_path), resolution=20.0) is None


def test_tile_timeout_then_ok(tmp_path):
    body = _tif_bytes(tmp_path)
    calls = []

    def h(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("lent")
        return _tiff_resp(body)
    (tmp_path / "c").mkdir()
    with _client(h):
        p = dl.download_tile(FEAT, str(tmp_path / "c"), resolution=20.0)
    assert p is not None and len(calls) == 2


def test_tile_cache_hit_and_corrupt_cache(tmp_path):
    cache = tmp_path / "c"
    cache.mkdir()
    body = _tif_bytes(tmp_path)
    seen = []
    with _client(lambda r: _tiff_resp(body), seen):
        p = dl.download_tile(FEAT, str(cache), resolution=20.0)
        assert dl.download_tile(FEAT, str(cache), resolution=20.0) == p
        assert len(seen) == 1
        # fichier tronque en cache -> on le jette et on retelecharge
        with open(p, "wb") as f:
            f.write(b"pas un tiff")
        assert dl.download_tile(FEAT, str(cache), resolution=20.0) == p
    assert len(seen) == 2


def test_get_dem_all_tiles_fail(dem_cache, tmp_path):
    def h(request):
        if "wfs" in request.url.path:
            return httpx.Response(200, json={"features": [FEAT]})
        return httpx.Response(503)
    with _client(h):
        with pytest.raises(DownloadError, match="Aucune dalle telechargee"):
            dl.get_dem(BBOX, resolution=20.0, cache_dir=str(tmp_path / "lidar"))


def test_get_dem_progress_steps(dem_cache, tmp_path):
    body = _tif_bytes(tmp_path)
    steps = []

    def h(request):
        if "wfs" in request.url.path:
            return httpx.Response(200, json={"features": [FEAT]})
        return _tiff_resp(body)
    with _client(h):
        dl.get_dem(BBOX, resolution=20.0, cache_dir=str(tmp_path / "lidar"),
                   progress_callback=lambda s, i, n: steps.append((s, i, n)))
    assert steps[0] == ("discover", 0, 1)
    assert ("download", 1, 1) in steps and steps[-1] == ("mosaic", 1, 1)


# ---- mosaique ----

def test_mosaic_bad_cache_is_rebuilt(dem_cache, tmp_path):
    tile = write_tif(make_dem(100, 2000, 2100), tmp_path / "t.tif", from_origin(1001000, 6544000, 10, 10))
    p = dl.build_mosaic([tile], BBOX, 10.0)
    with open(p, "wb") as f:
        f.write(b"casse")
    assert dl.build_mosaic([tile], BBOX, 10.0) == p
    with rasterio.open(p) as ds:
        assert ds.read(1).min() > 1900


def test_mosaic_aberrant_pixels_to_nodata(dem_cache, tmp_path):
    dem = make_dem(100, 2000, 2100)
    dem[:10, :10] = -5000.0
    tile = write_tif(dem, tmp_path / "t.tif", from_origin(1001000, 6544000, 10, 10))
    p = dl.build_mosaic([tile], BBOX, 10.0)
    with rasterio.open(p) as ds:
        a = ds.read(1)
    assert (a == dl.NODATA_VALUE).any() and a[a != dl.NODATA_VALUE].min() > 1900


# ---- Copernicus ----

def test_copernicus_tile_names():
    assert dl._copernicus_tile_names(WGS) == ["Copernicus_DSM_COG_10_N45_00_E006_00_DEM"]
    names = dl._copernicus_tile_names({"lon_min": -0.5, "lat_min": -0.5, "lon_max": 0.5, "lat_max": 0.5})
    assert len(names) == 4
    assert "Copernicus_DSM_COG_10_S01_00_W001_00_DEM" in names


def test_copernicus_download_then_cache(tmp_path):
    body = _tif_bytes(tmp_path)
    seen = []
    with _client(lambda r: _tiff_resp(body), seen):
        p = dl.download_copernicus_tile("Copernicus_X", str(tmp_path))
        assert p and os.path.exists(p)
        assert dl.download_copernicus_tile("Copernicus_X", str(tmp_path)) == p
        with open(p, "wb") as f:
            f.write(b"casse")
        assert dl.download_copernicus_tile("Copernicus_X", str(tmp_path)) == p
    assert len(seen) == 2


@pytest.mark.parametrize("handler", [
    lambda r: httpx.Response(404),
    lambda r: httpx.Response(200, content=b"pas un tiff"),
], ids=["404", "contenu_casse"])
def test_copernicus_failure_leaves_no_file(tmp_path, handler):
    with _client(handler):
        assert dl.download_copernicus_tile("Copernicus_X", str(tmp_path)) is None
    assert not os.path.exists(tmp_path / "Copernicus_X.tif")


def test_copernicus_no_tile_raises(dem_cache):
    with _client(lambda r: httpx.Response(503)):
        with pytest.raises(DownloadError, match="Copernicus") as e:
            dl.get_dem_copernicus(WGS, BBOX, 30.0)
    assert e.value.code == "dem_unavailable"


def test_copernicus_progress(dem_cache, tmp_path):
    tile = write_tif(make_dem(100, 2000, 2100), tmp_path / "t.tif", from_origin(1001000, 6544000, 10, 10))
    steps = []
    with patch.object(dl, "download_copernicus_tile", return_value=tile):
        dl.get_dem_copernicus(WGS, BBOX, 30.0, progress_callback=lambda s, i, n: steps.append(s))
    assert steps[0] == "download_copernicus" and steps[-1] == "mosaic"


# ---- Overpass (sentiers, obstacles) ----

def _way(tags, pts=((6.865, 45.865), (6.866, 45.866))):
    return {"type": "way", "tags": tags, "geometry": [{"lon": x, "lat": y} for x, y in pts]}


@pytest.fixture
def osm_cache(tmp_path):
    d = str(tmp_path / "osm")
    with patch.object(trails, "OSM_CACHE_DIR", d), patch.object(barriers, "OSM_CACHE_DIR", d):
        yield d


@pytest.mark.parametrize("mod,fn", [(trails, "download_trails"), (barriers, "download_barriers")])
def test_overpass_down_raises_after_rotation(osm_cache, mod, fn):
    seen = []
    with patch.object(mod.httpx, "post", mock_post(lambda r: httpx.Response(502), seen)):
        with pytest.raises(httpx.HTTPStatusError):
            getattr(mod, fn)(BBOX)
    assert len(seen) == mod.MAX_RETRIES
    # une tentative par serveur, dans l'ordre
    hosts = [r.url.host for r in seen]
    assert hosts == [httpx.URL(OVERPASS_URLS[i % len(OVERPASS_URLS)]).host for i in range(len(seen))]


@pytest.mark.parametrize("mod,fn,tags", [
    (trails, "download_trails", {"highway": "path", "sac_scale": "mountain_hiking"}),
    (barriers, "download_barriers", {"waterway": "river"}),
])
def test_overpass_ok_then_cache_hit(osm_cache, mod, fn, tags):
    payload = {"elements": [_way(tags), {"type": "node"}, _way({"highway": "path"}, pts=((6.86, 45.86),))]}
    seen = []
    with patch.object(mod.httpx, "post", mock_post(lambda r: httpx.Response(200, json=payload), seen)):
        gdf = getattr(mod, fn)(BBOX)
        again = getattr(mod, fn)(BBOX)
    assert len(gdf) == 1 and len(again) == 1
    assert gdf.crs.to_epsg() == 2154 and again.crs.to_epsg() == 2154
    assert len(seen) == 1


@pytest.mark.parametrize("mod,fn", [(trails, "download_trails"), (barriers, "download_barriers")])
def test_overpass_empty_not_cached(osm_cache, mod, fn):
    seen = []
    with patch.object(mod.httpx, "post", mock_post(lambda r: httpx.Response(200, json={"elements": []}), seen)):
        assert len(getattr(mod, fn)(BBOX)) == 0
        getattr(mod, fn)(BBOX)
    assert len(seen) == 2


def test_trail_gdf_none_when_overpass_down(osm_cache):
    with patch.object(trails.httpx, "post", mock_post(lambda r: httpx.Response(503))):
        assert trails.get_trail_gdf(BBOX) is None


def test_trail_cost_from_overpass(osm_cache, fake_transform):
    # chaine complete download -> classify -> raster, sentier T2 au milieu de la grille
    from alpineroute.utils import l93_to_wgs84
    a = l93_to_wgs84(1001002, 6541990)
    b = l93_to_wgs84(1001018, 6541990)
    payload = {"elements": [_way({"highway": "path", "sac_scale": "mountain_hiking"}, pts=(a, b))]}
    with patch.object(trails.httpx, "post", mock_post(lambda r: httpx.Response(200, json=payload))):
        r = trails.get_trail_cost(BBOX, fake_transform, (20, 20), resolution=1.0)
    assert r.shape == (20, 20)
    assert r[10, 10] < 1.0
    assert r[0, 0] == pytest.approx(1.0) or r[0, 0] > 1.0
