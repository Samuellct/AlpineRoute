# fixtures partagees pour les tests
import os

os.environ["ALPINEROUTE_SNOW_WATCH"] = "0"      # aucun releve de neige pendant les tests, config.py le lit a l'import

import geopandas as gpd
import numpy as np
import pytest
from unittest.mock import patch
from rasterio.transform import from_origin

from pytest_socket import enable_socket, socket_allow_hosts

from alpineroute.db.schema import init_db
from alpineroute.routing import gpx_graph, valhalla_client

# localhost seulement : --disable-socket casse la boucle asyncio sous windows
# (self-pipe en tcp local), donc on filtre les connexions au lieu de couper les sockets
LOCAL_HOSTS = ["127.0.0.1", "::1", "localhost"]
# le moteur du PC (port 8002) repondrait a la place des simulations : adresse reservee, donc bloquee
NO_VALHALLA = "http://192.0.2.1:8002"


def pytest_configure(config):
    config.addinivalue_line("markers", "network: touche une vraie source (sonde planifiee seulement)")
    config.addinivalue_line("markers", "real_cost_cache: vrai cache de cout, dans un dossier tmp")


@pytest.fixture(autouse=True)
def _no_network(request):
    """Toute connexion hors localhost leve SocketConnectBlockedError.
    Un test qui oublie de simuler IGN echoue au lieu de passer quand la source tombe."""
    if request.node.get_closest_marker("network"):
        yield
        return
    socket_allow_hosts(LOCAL_HOSTS, allow_unix_socket=True)
    yield
    enable_socket()


@pytest.fixture(autouse=True)
def _no_cost_cache(request, tmp_path):
    """Desactive le cache cost surface dans tous les tests pipeline.
    Evite qu'un cache reel interfere avec les mocks.
    Marqueur real_cost_cache -> vrai cache mais dans tmp_path."""
    if request.node.get_closest_marker("real_cost_cache"):
        cache_dir = str(tmp_path / "cost_cache")
        with patch("alpineroute.cost.cache.COST_CACHE_DIR", cache_dir):
            yield cache_dir
        return
    with patch("alpineroute.stages.terrain.get_cached_cost", return_value=None), \
         patch("alpineroute.stages.terrain.save_cost_cache"):
        yield


@pytest.fixture(autouse=True)
def _valhalla_state():
    # etat memorise d'un test a l'autre sinon ; et pas de vraie attente entre deux essais
    valhalla_client.reset_state()
    gpx_graph.set_network(None)     # un test qui recharge la biblio laissait son graphe aux suivants
    with patch("alpineroute.routing.valhalla_client.time.sleep"), \
         patch("alpineroute.routing.valhalla_client.VALHALLA_BASE_URL", NO_VALHALLA):
        yield


@pytest.fixture(autouse=True)
def edition_dir(tmp_path):
    """Pas d'edition par defaut : les tests ne lisent jamais celle du PC."""
    d = tmp_path / "edition"
    with patch("alpineroute.dem.edition.EDITION_DIR", str(d)):
        yield d


@pytest.fixture(autouse=True)
def no_glacier():
    # pas de contours par defaut (ni RGI du PC, absent en CI), un test qui en veut remplace la couche
    empty = gpd.GeoDataFrame(geometry=[], crs="EPSG:2154")
    with patch("alpineroute.routing.check.load_glaciers", return_value=empty) as m, \
         patch("alpineroute.stages.network_plan.load_glaciers", m):
        yield m


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path):
    # base sqlite tmp, initialisee : le pipeline ne lit jamais data/alpineroute.db
    # (en CI elle n'existe pas -> segments/zones en panne -> couche degradee)
    db = str(tmp_path / "pipeline.db")
    init_db(db)
    with patch("alpineroute.alpine.segments.DB_PATH", db), \
         patch("alpineroute.stages.context.DB_PATH", db), \
         patch("alpineroute.stages.persist.DB_PATH", db):
        yield db


# -- DEM synthetiques --

@pytest.fixture
def tiny_dem():
    """Plan incline 3000-3500m avec un peu de bruit."""
    rng = np.random.default_rng(42)
    rows, cols = 20, 20
    gradient = np.linspace(3000, 3500, rows).reshape(-1, 1)
    dem = np.broadcast_to(gradient, (rows, cols)).copy().astype(np.float32)
    dem += rng.normal(0, 2, dem.shape).astype(np.float32)
    return dem


@pytest.fixture
def flat_dem():
    """Terrain plat a 3000m pile."""
    return np.full((20, 20), 3000.0, dtype=np.float32)


@pytest.fixture
def fake_transform():
    """Affine 1m resolution centree sur Chamonix en L93."""
    # coin NW quelque part pres de l'Aiguille du Midi
    return from_origin(1001000.0, 6542000.0, 1.0, 1.0)


@pytest.fixture
def glacier_mask():
    """Masque glacier: bande centrale True."""
    mask = np.zeros((20, 20), dtype=bool)
    mask[8:12, :] = True
    return mask


# -- base SQLite temporaire --

@pytest.fixture
def tmp_db(tmp_path):
    """DB SQLite dans un dossier temporaire, tables creees."""
    db_file = str(tmp_path / "test.db")
    init_db(db_file)
    return db_file
