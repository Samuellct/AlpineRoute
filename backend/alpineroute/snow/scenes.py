# neige vue par Sentinel-2 : une grille a 20 m par jour d'image sur tout le rectangle de l'edition
# seul endroit qui va sur le reseau. On demande toujours le massif entier, jamais l'emprise d'un trajet

import json
import logging
import os
import re
import threading
from datetime import date, datetime, timedelta, timezone

import httpx
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from scipy.ndimage import binary_dilation

from alpineroute.config import (
    CRS_L93, HTTP_TIMEOUT, SNOW_CACHE_DIR, SNOW_CACHE_MAX_MB, SNOW_CHECK_S, SNOW_KEEP_DAYS, SNOW_RETRY_S,
)
from alpineroute.cost.landcover import FOREST, read_edition_classes, resample_to_grid
from alpineroute.dem.edition import component
from alpineroute.http_client import GDAL_HTTP_OPTIONS, HEADERS
from alpineroute.utils import l93_to_wgs84

logger = logging.getLogger(__name__)

SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"
GRID_M = 20
UNKNOWN, BARE, SNOW = 0, 1, 2
# neige franche, et seuil bas des versants a l'ombre (Gascoin et al. 2019). Entre les deux la reponse depend
# du seuil : inconnu, jamais "sans neige"
NDSI_SNOW, RED_SNOW = 0.40, 0.20
NDSI_MAYBE, RED_MAYBE = 0.15, 0.04
# classes SCL : vide, sature, sombre, ombre de nuage, eau, nuages, cirrus
SCL_BLIND = (0, 1, 2, 3, 6, 8, 9, 10)
SCL_CLOUD = (3, 8, 9, 10)
CLOUD_EDGE_PX = 3           # bord de nuage : 60 m
CLOUDY_PCT = 95             # image entierement bouchee, pas la peine de la lire
BANDS = ("green", "red", "swir16", "scl")
NAME = re.compile(r"(\d{4}-\d{2}-\d{2})\.tif")


def classify(green, red, swir, scl, forest=None):
    """Reflectances et classes SCL -> UNKNOWN, BARE ou SNOW par cellule."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ndsi = np.nan_to_num((green - swir) / (green + swir))
    out = np.full(scl.shape, BARE, np.uint8)
    out[(ndsi > NDSI_MAYBE) & (red > RED_MAYBE)] = UNKNOWN
    out[(ndsi > NDSI_SNOW) & (red > RED_SNOW)] = SNOW
    if forest is not None:
        out[forest & (out == BARE)] = UNKNOWN       # sous les arbres on ne voit pas le sol
    cloud = binary_dilation(np.isin(scl, SCL_CLOUD), iterations=CLOUD_EDGE_PX)
    out[cloud | np.isin(scl, SCL_BLIND)] = UNKNOWN
    return out


def grid():
    """(bbox L93, transform, forme) du massif, None sans edition."""
    c = component("mnt")
    if c is None:
        return None
    x0, y0, x1, y1 = c["bbox_l93"]
    return (x0, y0, x1, y1), from_origin(x0, y1, GRID_M, GRID_M), ((y1 - y0) // GRID_M, (x1 - x0) // GRID_M)


def _bbox_wgs84(b):
    corners = [l93_to_wgs84(x, y) for x in (b[0], b[2]) for y in (b[1], b[3])]
    lon, lat = zip(*corners)
    return [float(v) for v in (min(lon), min(lat), max(lon), max(lat))]


def search(bbox, first, last):
    """{jour: [images]} entre deux dates, les images bouchees en moins."""
    body = {"collections": ["sentinel-2-l2a"], "bbox": bbox, "limit": 200, "datetime": f"{first}T00:00:00Z/{last}T23:59:59Z"}
    r = httpx.post(SEARCH_URL, json=body, headers=HEADERS, timeout=HTTP_TIMEOUT)
    r.raise_for_status()
    days = {}
    for item in r.json()["features"]:
        if item["properties"].get("eo:cloud_cover", 0) < CLOUDY_PCT:
            days.setdefault(item["properties"]["datetime"][:10], []).append(item)
    return days


def _band(job):
    item, name, transform, shape = job
    how = Resampling.nearest if name == "scl" else Resampling.average
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT=str(HTTP_TIMEOUT), **GDAL_HTTP_OPTIONS), \
         rasterio.open("/vsicurl/" + item["assets"][name]["href"]) as src, \
         WarpedVRT(src, crs=CRS_L93, transform=transform, height=shape[0], width=shape[1], resampling=how) as v:
        a = v.read(1)
    if name == "scl":
        return a
    a = a.astype(np.float32) * 1e-4
    # le catalogue a deja retire le decalage de 0,1 de la plupart des images
    return a if item["properties"].get("earthsearch:boa_offset_applied", True) else np.maximum(a - 0.1, 0)


def _forest(b, transform, shape):
    found = read_edition_classes(dict(zip(("xmin", "ymin", "xmax", "ymax"), b)))
    if found is None:
        return None
    return resample_to_grid((found[0] == FOREST).astype(np.uint8), shape, found[1], transform, fill=0).astype(bool)


def read_day(items, where, forest=None):
    """Toutes les dalles d'un jour reunies : la premiere qui voit le sol l'emporte."""
    _, transform, shape = where
    jobs = [(item, name, transform, shape) for item in items for name in BANDS]
    # une bande apres l'autre : a plusieurs fils GDAL finit par se bloquer, et rien ne presse ici
    bands = [_band(j) for j in jobs]
    out = np.zeros(shape, np.uint8)
    for i in range(len(items)):
        one = classify(*bands[4 * i:4 * i + 4], forest)
        out = np.where(out == UNKNOWN, one, out)
    return out


def stored(folder=None):
    """{jour: chemin} des grilles deja faites."""
    folder = folder or SNOW_CACHE_DIR
    try:
        names = os.listdir(folder)
    except OSError:
        return {}
    return {date.fromisoformat(m[1]): os.path.join(folder, m[0]) for m in map(NAME.fullmatch, names) if m}


def save(day, grid_u8, transform, folder=None):
    folder = folder or SNOW_CACHE_DIR
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{day}.tif")
    h, w = grid_u8.shape
    # ecrit a cote puis renomme : un calcul ne lit jamais une grille a moitie faite
    with rasterio.open(path + ".tmp", "w", driver="GTiff", height=h, width=w, count=1, dtype="uint8", crs=CRS_L93,
                       transform=transform, compress="deflate") as ds:
        ds.write(grid_u8, 1)
    os.replace(path + ".tmp", path)


def prune(today, folder=None):
    """Trop vieilles, ou au-dela du plafond : les plus anciennes partent."""
    left = sorted(stored(folder).items(), reverse=True)
    total = 0
    for day, path in left:
        total += os.path.getsize(path)
        if (today - day).days > SNOW_KEEP_DAYS or total > SNOW_CACHE_MAX_MB * 1e6:
            os.remove(path)


def refresh(today=None, stop=None):
    """Lit les images nouvelles. -> nombre de jours ajoutes"""
    today = today or datetime.now(timezone.utc).date()
    where = grid()
    if where is None:
        return 0
    have = stored()
    days = search(_bbox_wgs84(where[0]), today - timedelta(days=SNOW_KEEP_DAYS), today)
    # la derniere d'abord. Un jour recent revient : ses autres dalles arrivent plus tard dans la journee
    todo = sorted((d for d in days if date.fromisoformat(d) not in have or (today - date.fromisoformat(d)).days < 2), reverse=True)
    forest = _forest(*where) if todo else None
    for d in todo:
        if stop is not None and stop.is_set():
            break
        seen = read_day(days[d], where, forest)
        save(d, seen, where[1])
        logger.info("neige du %s : %.0f %% du massif visible", d, 100 * (seen != UNKNOWN).mean())
    prune(today)
    return len(todo)


def watch(stop):
    """Releve en tache de fond, du demarrage a l'arret du serveur."""
    while not stop.is_set():
        try:
            refresh(stop=stop)
            wait = SNOW_CHECK_S
        except (httpx.HTTPError, rasterio.errors.RasterioError, OSError, KeyError, json.JSONDecodeError) as e:
            logger.warning("releve de neige impossible, nouvel essai dans %d min : %s", SNOW_RETRY_S // 60, e)
            wait = SNOW_RETRY_S
        stop.wait(wait)


def start():
    """-> evenement qui arrete le releve"""
    stop = threading.Event()
    threading.Thread(target=watch, args=(stop,), name="neige", daemon=True).start()
    return stop
