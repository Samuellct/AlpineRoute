# helpers partages : MNT synthetique + patchs du pipeline (pas de reseau)

import importlib
import pkgutil
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from alpineroute import pipeline, stages

TRANSFORM = from_origin(1001000.0, 6542000.0, 1.0, 1.0)
BBOX_L93 = {"xmin": 1001000.0, "ymin": 6541950.0, "xmax": 1001050.0, "ymax": 6542000.0}
BBOX_WGS84 = {"lon_min": 6.86, "lat_min": 45.86, "lon_max": 6.87, "lat_max": 45.87}


def make_dem(size=50, lo=2800, hi=3200, seed=42):
    rng = np.random.default_rng(seed)
    g = np.linspace(lo, hi, size).reshape(-1, 1)
    dem = np.broadcast_to(g, (size, size)).copy().astype(np.float32)
    dem += rng.normal(0, 5, dem.shape).astype(np.float32)
    return dem


def write_tif(dem, path, transform=TRANSFORM, tags=None):
    profile = {"driver": "GTiff", "dtype": "float32", "width": dem.shape[1],
               "height": dem.shape[0], "count": 1, "crs": CRS.from_epsg(2154),
               "transform": transform}
    with rasterio.open(str(path), "w", **profile) as dst:
        dst.write(dem, 1)
        if tags:
            dst.update_tags(**tags)
    return str(path)


def as_dem(path):
    """Un tif lu comme get_dem le rendrait."""
    from alpineroute.dem.download import Dem
    with rasterio.open(path) as ds:
        native = ds.tags().get("DEM_NATIVE_RES_M")
        return Dem(ds.read(1).astype(np.float32), ds.transform, ds.tags().get("DEM_SOURCE", "unknown"),
                   native and float(native))


def fake_w2p(start_rc=(5, 5), end_rc=(45, 45)):
    n = [0]
    def _m(lat, lon, transform, shape):
        r, c = [start_rc, end_rc][min(n[0], 1)]
        n[0] += 1
        return r, c, 1001000.0 + c, 6542000.0 - r
    return _m


def fake_req(**kw):
    from alpineroute.api.models import RouteRequest
    d = dict(start_lat=45.865, start_lon=6.865, end_lat=45.868, end_lon=6.868,
             resolution=1.0, month=7, acclimatized=True, n_alternatives=0,
             save=False)
    d.update(kw)
    return RouteRequest(**d)


def modules_with(name):
    """Etages du pipeline qui lisent ce nom."""
    found = [m for m in (pipeline, *(importlib.import_module(f"alpineroute.stages.{x.name}") for x in pkgutil.iter_modules(stages.__path__)))
             if hasattr(m, name)]
    assert found, f"{name} n'est lu par aucun etage"
    return found


def pipeline_patches(dem_path=None, **overrides):
    """ExitStack avec les deps du pipeline coupees.
    overrides: nom -> patch kwargs (ex get_trail_cost={"return_value": arr}).
    Passer un nom avec None pour NE PAS le patcher (vraie fonction)."""
    base = {
        "valhalla_available": {"return_value": False},
        "get_barrier_masks": {"return_value": None},
        "get_trail_cost": {"return_value": None},
        "get_glacier_mask": {"return_value": None},
        "get_landcover_cost": {"return_value": None},
        "list_zones": {"return_value": []},
        "compute_bbox": {"return_value": {"bbox_l93": BBOX_L93, "bbox_wgs84": BBOX_WGS84}},
        "wgs84_to_pixel": {"side_effect": fake_w2p()},
    }
    if dem_path is not None:
        base["get_dem"] = {"return_value": as_dem(dem_path)}
    base.update(overrides)
    stack = ExitStack()
    for name, kw in base.items():
        if kw is None:
            continue
        mock = MagicMock(**kw)
        for mod in modules_with(name):
            stack.enter_context(patch.object(mod, name, mock))
    return stack


def mock_client_factory(handler, seen=None):
    """Remplace httpx.Client par un client a MockTransport.
    seen: liste ou on range les requetes (pour verifier les en-tetes)."""
    real = httpx.Client

    def _handler(request):
        if seen is not None:
            seen.append(request)
        return handler(request)

    def f(*a, **k):
        k.pop("transport", None)
        return real(*a, transport=httpx.MockTransport(_handler), **k)
    return f
