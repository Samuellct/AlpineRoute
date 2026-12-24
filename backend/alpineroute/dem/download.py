# Dl lidar HD mnt + fallback Copernicus GLO-30

import os
import math
import time
import logging
from contextlib import ExitStack
from urllib.parse import urlparse, parse_qs, urlencode

import httpx
import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds

from alpineroute.config import (
    WFS_URL, WFS_TYPENAME, HTTP_TIMEOUT, MAX_RETRIES, RETRY_DELAY,
    CRS_L93, CRS_WGS84, NODATA_VALUE, DEM_CACHE_DIR,
    COPERNICUS_S3_BASE, COPERNICUS_DL_TIMEOUT,
)
from alpineroute.utils import DownloadError, DataNotFoundError
from alpineroute.http_client import HEADERS

logger = logging.getLogger(__name__)


# --- WFS discovery ---
WFS_PAGE = 500

def discover_tiles(bbox_l93, resolution=1.0):
    """Interroge le WFS metadonnees Lidar HD : dalles qui intersectent la bbox.
    Retourne la liste de features GeoJSON, une par dalle (coordonnees_nw)."""
    # bbox retrecie d'1 m : les bords alignes au km ramenent sinon les dalles voisines
    # qui ne font que toucher (206 au lieu de 156 sur Chamonix)
    b = bbox_l93
    bbox_str = (f"{b['xmin'] + 1:.0f},{b['ymin'] + 1:.0f},"
                f"{b['xmax'] - 1:.0f},{b['ymax'] - 1:.0f}")

    params = {
        "SERVICE": "WFS",
        "VERSION": "2.0.0",
        "REQUEST": "GetFeature",
        "TYPENAMES": WFS_TYPENAME,
        "OUTPUTFORMAT": "application/json",
        "BBOX": f"{bbox_str},EPSG:2154",
        "COUNT": str(WFS_PAGE),
    }

    logger.info("WFS query bbox L93: %s", bbox_str)
    # toute panne du WFS = erreur typee ; pas de repli ici (zone peut-etre couverte)
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT, headers=HEADERS) as client:
            features = []
            while True:   # au-dela de WFS_PAGE dalles la reponse est tronquee sans le dire
                resp = client.get(WFS_URL, params={**params, "STARTINDEX": str(len(features))})
                resp.raise_for_status()
                page = resp.json()["features"]
                features += page
                if len(page) < WFS_PAGE:
                    break
    except httpx.HTTPStatusError as e:
        logger.warning("WFS lidar HTTP %d: %s", e.response.status_code, e.response.text[:300])
        raise DownloadError(f"WFS Lidar HD: HTTP {e.response.status_code}", code="dem_unavailable")
    except httpx.HTTPError as e:
        logger.warning("WFS lidar injoignable: %s", e)
        raise DownloadError(f"WFS Lidar HD injoignable ({type(e).__name__})", code="dem_unavailable")
    except (ValueError, KeyError, TypeError) as e:
        logger.warning("WFS lidar reponse illisible: %s", e)
        raise DownloadError("WFS Lidar HD: reponse illisible", code="dem_unavailable")

    # dedoublonnage par dalle (edition la plus recente) + on vire les voisines :
    # le WFS teste l'intersection sur des polygones WGS84, il renvoie les dalles
    # qui touchent juste le bord (165 pour 121 sur une emprise de 11 x 11 km)
    by_tile = {}
    for f in features:
        props = f.get("properties", {})
        key = props.get("coordonnees_nw") or props.get("url_mnt")
        if not key:
            continue
        if not _tile_intersects(props.get("coordonnees_nw"), bbox_l93):
            continue
        prev = by_tile.get(key)
        if prev is None or props.get("date_edition", "") > prev["properties"].get("date_edition", ""):
            by_tile[key] = f
    if len(by_tile) != len(features):
        logger.info("WFS: %d features -> %d dalles uniques", len(features), len(by_tile))
    features = list(by_tile.values())
    logger.info("%d dalles trouvees", len(features))
    return features


def _tile_intersects(nw, bbox_l93):
    """coordonnees_nw 'XXXX-YYYY' (km, coin NW) : la dalle de 1 km recoupe-t-elle la bbox ?"""
    if not nw:
        return True  # pas d'info, on garde
    try:
        x_km, y_km = (int(v) for v in nw.split("-"))
    except ValueError:
        return True
    x0, y1 = x_km * 1000, y_km * 1000
    x1, y0 = x0 + 1000, y1 - 1000
    b = bbox_l93
    return x0 < b["xmax"] and x1 > b["xmin"] and y0 < b["ymax"] and y1 > b["ymin"]


# dl d'une dalle

def _tile_name(props):
    nw = props.get("coordonnees_nw")
    if nw:
        return "LHD_FXX_{}_MNT".format(nw.replace("-", "_"))
    return None


def _build_tile_url(tile_feature, resolution):
    """URL WMS-R de la dalle (url_mnt) avec WIDTH/HEIGHT pour la resolution voulue.
    L'emprise vient du BBOX de l'URL (decale d'un demi-pixel, 997999.75...)."""
    props = tile_feature.get("properties", {})
    base_url = props.get("url_mnt", "")
    if not base_url:
        return None

    parsed = urlparse(base_url)
    params = parse_qs(parsed.query, keep_blank_values=True)

    try:
        parts = [float(x) for x in params["BBOX"][0].split(",")]
        width_m = parts[2] - parts[0]
        height_m = parts[3] - parts[1]
    except (KeyError, IndexError, ValueError):
        width_m, height_m = 1000, 1000

    width_px = int(round(width_m / resolution))
    height_px = int(round(height_m / resolution))

    flat_params = {k: v[0] for k, v in params.items()}
    flat_params["WIDTH"] = str(width_px)
    flat_params["HEIGHT"] = str(height_px)

    new_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}?{urlencode(flat_params)}"
    return new_url, width_px, height_px


def download_tile(tile_feature, cache_dir, resolution=1.0):
    """Telecharge une dalle, retourne le path du fichier. Verifie le cache."""
    props = tile_feature.get("properties", {})
    tile_name = _tile_name(props)
    if tile_name is None:
        logger.warning("dalle sans coordonnees_nw, skip: %s", str(props)[:120])
        return None
    out_path = os.path.join(cache_dir, f"{tile_name}_{resolution}m.tif")

    # check cache
    if os.path.exists(out_path):
        try:
            with rasterio.open(out_path) as ds:
                _ = ds.shape
            logger.debug("cache hit: %s", tile_name)
            return out_path
        except (RasterioIOError, OSError):
            os.remove(out_path)

    result = _build_tile_url(tile_feature, resolution)
    if result is None:
        logger.warning("pas d'url pour %s, skip", tile_name)
        return None

    url, w, h = result
    logger.info("download %s (%dx%d)...", tile_name, w, h)

    for attempt in range(MAX_RETRIES):
        try:
            with httpx.Client(timeout=HTTP_TIMEOUT, headers=HEADERS) as client:
                resp = client.get(url)

            # 429 / 5xx : on attend plus a chaque fois (la Geoplateforme bannit sans preavis)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = RETRY_DELAY * (attempt + 1)
                try:
                    wait = max(wait, min(float(resp.headers.get("retry-after", 0)), 30.0))
                except ValueError:
                    pass
                logger.warning("dalle %s: HTTP %d, attente %.0fs (%d/%d)",
                               tile_name, resp.status_code, wait, attempt + 1, MAX_RETRIES)
                if attempt < MAX_RETRIES - 1:
                    time.sleep(wait)
                continue
            resp.raise_for_status()

            ct = resp.headers.get("content-type", "")
            if "tiff" not in ct and "image" not in ct:
                logger.warning("reponse inattendue (%s): %s", ct, resp.text[:200])
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                    continue
                return None

            with open(out_path, "wb") as f:
                f.write(resp.content)

            # verif rapide
            with rasterio.open(out_path) as ds:
                _ = ds.shape
            return out_path

        except Exception as e:
            logger.warning("retry %d/%d: %s", attempt + 1, MAX_RETRIES, e)
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)

    return None


# ==== Mosaic + crop ====

# source du MNT ecrite dans les tags du GeoTIFF : elle suit le fichier (cache compris)
DEM_SOURCES = {
    "lidar_hd": {"native_res_m": 0.5, "prefix": "dem"},
    "copernicus_30m": {"native_res_m": 30.0, "prefix": "dem_cop30"},
}


def read_dem_source(dem_path):
    """{"source", "native_res_m"} lus dans les tags ; "unknown" si absents."""
    with rasterio.open(dem_path) as ds:
        tags = ds.tags()
    src = tags.get("DEM_SOURCE")
    if not src:
        return {"source": "unknown", "native_res_m": None}
    try:
        native = float(tags.get("DEM_NATIVE_RES_M"))
    except (TypeError, ValueError):
        native = DEM_SOURCES.get(src, {}).get("native_res_m")
    return {"source": src, "native_res_m": native}


def build_mosaic(tile_paths, bbox_l93, resolution, source="lidar_hd"):
    """Merge les dalles, reproject/crop sur la bbox, retourne le path."""
    if not tile_paths:
        raise DataNotFoundError("Aucune dalle a traiter")

    output_dir = os.path.join(DEM_CACHE_DIR, "mosaic")
    os.makedirs(output_dir, exist_ok=True)
    # les 4 bords dans le nom, sinon 2 bbox de meme coin SW partagent le fichier
    b = bbox_l93
    output_path = os.path.join(
        output_dir,
        f"{DEM_SOURCES[source]['prefix']}_{b['xmin']:.0f}_{b['ymin']:.0f}_"
        f"{b['xmax']:.0f}_{b['ymax']:.0f}_{resolution}m.tif"
    )

    # check cache mosaic (emprise + res verifiees, pas juste le nom)
    if os.path.exists(output_path):
        try:
            with rasterio.open(output_path) as ds:
                same_grid = (
                    np.allclose([ds.bounds.left, ds.bounds.bottom, ds.bounds.right, ds.bounds.top],
                                [b["xmin"], b["ymin"], b["xmax"], b["ymax"]], atol=resolution / 2)
                    and np.isclose(ds.res[0], resolution)
                )
                data = ds.read(1)
                if same_grid and (data != NODATA_VALUE).any():
                    logger.info("mosaic en cache: %s", output_path)
                    return output_path
            logger.info("mosaic en cache invalide (emprise/res), on refait")
        except (RasterioIOError, OSError):
            pass

    logger.info("merge %d dalles...", len(tile_paths))
    with ExitStack() as stack:
        datasets = [stack.enter_context(rasterio.open(p)) for p in tile_paths]

        if len(datasets) == 1:
            mosaic = datasets[0].read(1)
            mosaic_transform = datasets[0].transform
            mosaic_crs = datasets[0].crs
            src_nodata = datasets[0].nodata
        else:
            mosaic, mosaic_transform = merge(datasets, nodata=NODATA_VALUE)
            mosaic = mosaic[0]
            mosaic_crs = datasets[0].crs
            src_nodata = NODATA_VALUE

    # target grid
    width = int(round((bbox_l93["xmax"] - bbox_l93["xmin"]) / resolution))
    height = int(round((bbox_l93["ymax"] - bbox_l93["ymin"]) / resolution))

    dst_transform = from_bounds(
        bbox_l93["xmin"], bbox_l93["ymin"],
        bbox_l93["xmax"], bbox_l93["ymax"],
        width, height,
    )
    dst_array = np.full((height, width), NODATA_VALUE, dtype=np.float32)

    logger.info("reproject -> L93, %dx%d, res=%sm", width, height, resolution)
    reproject(
        source=mosaic.astype(np.float32),
        destination=dst_array,
        src_transform=mosaic_transform,
        src_crs=mosaic_crs,
        dst_transform=dst_transform,
        dst_crs=CRS_L93,
        resampling=Resampling.bilinear,
        src_nodata=src_nodata if src_nodata is not None else NODATA_VALUE,
        dst_nodata=NODATA_VALUE,
    )

    # nettoyage artefacts
    bad = dst_array < -100
    if bad.any():
        logger.info("fix %d pixels aberrants -> nodata", bad.sum())
        dst_array[bad] = NODATA_VALUE

    # ecriture
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": width,
        "height": height,
        "count": 1,
        "crs": CRS_L93,
        "transform": dst_transform,
        "nodata": NODATA_VALUE,
        "compress": "deflate",
        "predictor": 2,
        "tiled": True,
    }

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(dst_array, 1)
        dst.update_tags(DEM_SOURCE=source,
                        DEM_NATIVE_RES_M=str(DEM_SOURCES[source]["native_res_m"]))

    logger.info("mosaic ecrite: %s", output_path)
    return output_path


# --- Fallback Copernicus GLO-30 ---

def _copernicus_tile_names(bbox_wgs84):
    """Calcule les noms de tuiles Copernicus qui couvrent la bbox.
    Chaque tuile = 1 deg x 1 deg."""
    lat_min = int(math.floor(bbox_wgs84["lat_min"]))
    lat_max = int(math.floor(bbox_wgs84["lat_max"]))
    lon_min = int(math.floor(bbox_wgs84["lon_min"]))
    lon_max = int(math.floor(bbox_wgs84["lon_max"]))

    tiles = []
    for lat in range(lat_min, lat_max + 1):
        for lon in range(lon_min, lon_max + 1):
            lat_str = f"N{lat:02d}" if lat >= 0 else f"S{abs(lat):02d}"
            lon_str = f"E{lon:03d}" if lon >= 0 else f"W{abs(lon):03d}"
            name = f"Copernicus_DSM_COG_10_{lat_str}_00_{lon_str}_00_DEM"
            tiles.append(name)
    return tiles


def download_copernicus_tile(tile_name, cache_dir):
    """Telecharge une tuile Copernicus depuis S3. Retourne le path ou None."""
    out_path = os.path.join(cache_dir, f"{tile_name}.tif")

    if os.path.exists(out_path):
        try:
            with rasterio.open(out_path) as ds:
                _ = ds.shape
            logger.debug("copernicus cache hit: %s", tile_name)
            return out_path
        except (RasterioIOError, OSError):
            os.remove(out_path)

    url = f"{COPERNICUS_S3_BASE}/{tile_name}/{tile_name}.tif"
    logger.info("copernicus download %s...", tile_name)

    try:
        with httpx.Client(timeout=COPERNICUS_DL_TIMEOUT, follow_redirects=True, headers=HEADERS) as client:
            resp = client.get(url)
            resp.raise_for_status()

        with open(out_path, "wb") as f:
            f.write(resp.content)

        # verif rapide
        with rasterio.open(out_path) as ds:
            _ = ds.shape
        logger.info("copernicus ok (%s, %.1f MB)", tile_name, len(resp.content) / 1024 / 1024)
        return out_path

    except Exception as e:
        logger.warning("copernicus echec %s: %s", tile_name, e)
        if os.path.exists(out_path):
            os.remove(out_path)
        return None


def get_dem_copernicus(bbox_wgs84, bbox_l93, resolution, cache_dir=None,
                       progress_callback=None):
    """Fallback: telecharge les tuiles Copernicus GLO-30 et construit la mosaic.
    Resolution native ~30m, on resample sur la grille L93 demandee."""
    if cache_dir is None:
        cache_dir = os.path.join(DEM_CACHE_DIR, "copernicus")
    os.makedirs(cache_dir, exist_ok=True)

    tile_names = _copernicus_tile_names(bbox_wgs84)
    logger.info("copernicus: %d tuiles a verifier", len(tile_names))

    tile_paths = []
    for i, name in enumerate(tile_names):
        if progress_callback:
            progress_callback("download_copernicus", i, len(tile_names))
        path = download_copernicus_tile(name, cache_dir)
        if path:
            tile_paths.append(path)

    if not tile_paths:
        raise DownloadError("Aucune tuile Copernicus telechargee", code="dem_unavailable")

    if progress_callback:
        progress_callback("download_copernicus", len(tile_names), len(tile_names))

    # reuse build_mosaic - les tuiles sont en WGS84 mais build_mosaic
    # fait le reproject vers L93
    if progress_callback:
        progress_callback("mosaic", 0, 1)
    dem_path = build_mosaic(tile_paths, bbox_l93, resolution, source="copernicus_30m")
    if progress_callback:
        progress_callback("mosaic", 1, 1)

    return dem_path


# pipeline complet

def get_dem(bbox_l93, resolution=1.0, cache_dir=None, progress_callback=None,
            bbox_wgs84=None):
    """Pipeline complet: discover > download > mosaic.
    Si le WFS repond sans aucune dalle (hors couverture Lidar), repli Copernicus 30 m,
    marque dans les tags du fichier (read_dem_source) ; une panne du WFS leve, sans repli.
    Retourne le chemin du MNT final.
    progress_callback(step, current, total) pour SSE."""
    if cache_dir is None:
        cache_dir = os.path.join(DEM_CACHE_DIR, "lidar_hd")
    os.makedirs(cache_dir, exist_ok=True)

    # 1. discover dalles IGN
    if progress_callback:
        progress_callback("discover", 0, 1)
    features = discover_tiles(bbox_l93, resolution)

    # pas de dalle IGN -> fallback Copernicus (zone hors France)
    if not features:
        if bbox_wgs84 is None:
            raise DownloadError("Aucune dalle IGN, et pas de bbox WGS84 pour le fallback Copernicus", code="dem_unavailable")
        logger.warning("aucune dalle Lidar HD sur la bbox, repli Copernicus GLO-30 (30 m)")
        return get_dem_copernicus(bbox_wgs84, bbox_l93, resolution,
                                  progress_callback=progress_callback)

    # 2. download
    tile_paths = []
    for i, feat in enumerate(features):
        if progress_callback:
            progress_callback("download", i, len(features))

        path = download_tile(feat, cache_dir, resolution)
        if path:
            tile_paths.append(path)
            time.sleep(0.2)  # courtoisie API

    if not tile_paths:
        raise DownloadError("Aucune dalle telechargee avec succes", code="dem_unavailable")

    if progress_callback:
        progress_callback("download", len(features), len(features))

    # 3. mosaic
    if progress_callback:
        progress_callback("mosaic", 0, 1)
    dem_path = build_mosaic(tile_paths, bbox_l93, resolution)

    if progress_callback:
        progress_callback("mosaic", 1, 1)

    return dem_path
