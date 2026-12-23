# contrats des sources reelles : tournent dans la sonde du lundi, jamais en CI ordinaire
# (marqueur network, deselectionne par defaut). Un echec ici = la source a change, pas le code.
#   cd backend && pytest tests/contract -m network
#
# overpass absent expres : l'instance publique refuse les scripts (502) depuis 2026-12,
# a remplacer par osmium + PBF date. TODO: contrat du PBF quand osmium sera branche

import httpx
import pytest
import rasterio

import alpineroute.dem.download as dl
from alpineroute.config import WFS_URL, WFS_TYPENAME, COPERNICUS_S3_BASE
from alpineroute.http_client import HEADERS
from alpineroute.routing.network import valhalla_available, valhalla_route, valhalla_locate

pytestmark = pytest.mark.network

# emprise temoin Chamonix : 24 dalles Lidar HD (mesure du 2026-12-22)
TEMOIN = {"xmin": 998386, "ymin": 6540644, "xmax": 1001264, "ymax": 6545233}


def test_wfs_layer_declared():
    r = httpx.get(WFS_URL, params={"SERVICE": "WFS", "REQUEST": "GetCapabilities"},
                  headers=HEADERS, timeout=60)
    assert r.status_code == 200
    assert WFS_TYPENAME in r.text, "couche WFS du code absente du GetCapabilities"


def test_wfs_known_tiles_chamonix():
    feats = dl.discover_tiles(TEMOIN)
    assert len({f["properties"]["coordonnees_nw"] for f in feats}) == 24


def test_wmsr_tile_is_geotiff(tmp_path):
    feat = dl.discover_tiles(TEMOIN)[0]
    # 20 m -> 50 x 50 px, on ne tire pas la dalle entiere
    path = dl.download_tile(feat, str(tmp_path), resolution=20.0)
    assert path is not None
    with rasterio.open(path) as ds:
        assert ds.shape == (50, 50)
        assert (ds.read(1) > 0).any()


def test_copernicus_tile_reachable():
    name = dl._copernicus_tile_names({"lon_min": 6.8, "lat_min": 45.8, "lon_max": 6.9, "lat_max": 45.9})[0]
    r = httpx.head(f"{COPERNICUS_S3_BASE}/{name}/{name}.tif", headers=HEADERS,
                   timeout=60, follow_redirects=True)
    assert r.status_code == 200


# valhalla : seulement si un conteneur tourne (banc local ou docker compose)
class TestValhalla:
    @pytest.fixture(autouse=True)
    def _skip_if_no_valhalla(self):
        if not valhalla_available():
            pytest.skip("Valhalla not running")

    def test_chamonix_montenvers(self):
        result = valhalla_route((45.92366, 6.86864), (45.930341, 6.918502))
        assert result is not None
        assert 3 <= result["distance_km"] <= 15
        assert len(result["coords"]) > 5

    def test_locate_chamonix(self):
        assert valhalla_locate((45.92366, 6.86864)) is not None
