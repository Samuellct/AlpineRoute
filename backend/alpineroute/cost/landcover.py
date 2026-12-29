# occupation du sol dans la surface de cout : raster de l'edition, sinon WorldCover en ligne

import logging
from contextlib import ExitStack

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling, calculate_default_transform
from rasterio.windows import from_bounds

from alpineroute.config import (
    CRS_L93, CRS_WGS84, LANDCOVER_MULTIPLIERS, WORLDCOVER_URL_PATTERN,
)
from alpineroute.dem.edition import component, file_path
from alpineroute.utils import DownloadError
from alpineroute.http_client import GDAL_HTTP_OPTIONS

logger = logging.getLogger(__name__)

# classes de l'app, codes du raster de l'edition
UNKNOWN, GRASS, MINERAL, SHRUB, OPEN_FOREST, FOREST, BUILDING, LAKE = range(8)
CLASS_NAMES = {GRASS: "grass", MINERAL: "mineral", SHRUB: "shrub", OPEN_FOREST: "open_forest",
               FOREST: "forest", BUILDING: "building", LAKE: "lake", UNKNOWN: "unknown"}
WORLDCOVER_CLASSES = {10: FOREST, 20: SHRUB, 30: GRASS, 40: GRASS, 50: BUILDING, 60: MINERAL,
                      70: MINERAL, 80: LAKE, 90: SHRUB, 95: SHRUB, 100: GRASS}


WORLDCOVER_TILE_DEG = 3     # une tuile couvre 3 x 3 deg, nommee par son coin SW


def get_worldcover_tile_name(lat, lon):
    """Determine le nom de la tuile WorldCover pour des coords."""
    lat0, lon0 = (int(np.floor(v / WORLDCOVER_TILE_DEG)) * WORLDCOVER_TILE_DEG for v in (lat, lon))
    lat_str = f"N{lat0:02d}" if lat0 >= 0 else f"S{abs(lat0):02d}"
    lon_str = f"E{lon0:03d}" if lon0 >= 0 else f"W{abs(lon0):03d}"
    return f"{lat_str}{lon_str}"


def worldcover_tiles(bbox_wgs84):
    """Toutes les tuiles touchees par l'emprise."""
    def corners(a, b):
        return [a, *range(int(np.floor(a / WORLDCOVER_TILE_DEG) + 1) * WORLDCOVER_TILE_DEG, int(np.ceil(b)), WORLDCOVER_TILE_DEG)]
    b = bbox_wgs84
    return [get_worldcover_tile_name(lat, lon) for lat in corners(b["lat_min"], b["lat_max"])
            for lon in corners(b["lon_min"], b["lon_max"])]


def load_worldcover_windowed(bbox_wgs84):
    """Lecture fenetree des tuiles WorldCover via /vsicurl/. Une seule en echec : pas de couche du tout."""
    names = worldcover_tiles(bbox_wgs84)
    logger.info("WorldCover %s via vsicurl", ", ".join(names))
    bounds = tuple(bbox_wgs84[k] for k in ("lon_min", "lat_min", "lon_max", "lat_max"))
    try:
        with rasterio.Env(**GDAL_HTTP_OPTIONS), ExitStack() as stack:
            tiles = [stack.enter_context(rasterio.open("/vsicurl/" + WORLDCOVER_URL_PATTERN.format(tile=n)))
                     for n in names]
            if len(tiles) > 1:
                data, transform = merge(tiles, bounds=bounds)
                return data[0], transform, tiles[0].crs
            window = from_bounds(*bounds, tiles[0].transform)
            return tiles[0].read(1, window=window), tiles[0].window_transform(window), tiles[0].crs
    except Exception as e:
        raise DownloadError(f"WorldCover: {e}")


def reproject_worldcover_l93(data, src_transform, src_crs, bbox_l93, bbox_wgs84):
    """Reprojette WorldCover en L93 a 10m (nearest pour categorique)."""
    dst_res = 10
    width = int((bbox_l93["xmax"] - bbox_l93["xmin"]) / dst_res)
    height = int((bbox_l93["ymax"] - bbox_l93["ymin"]) / dst_res)

    dst_transform, _, _ = calculate_default_transform(
        src_crs, CRS_L93,
        data.shape[1], data.shape[0],
        left=bbox_wgs84["lon_min"], bottom=bbox_wgs84["lat_min"],
        right=bbox_wgs84["lon_max"], top=bbox_wgs84["lat_max"],
        dst_width=width, dst_height=height,
    )

    dst = np.zeros((height, width), dtype=np.uint8)
    reproject(
        source=data,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=CRS_L93,
        resampling=Resampling.nearest,
    )

    logger.info("WorldCover L93: %dx%d @ %dm", width, height, dst_res)
    return dst, dst_transform


def build_landcover_cost(classes):
    """Multiplicateur de cout par cellule depuis les classes de l'app."""
    lut = np.ones(256, dtype=np.float32)
    for code, name in CLASS_NAMES.items():
        lut[code] = LANDCOVER_MULTIPLIERS[name]
    return lut[classes]


def classes_from_worldcover(data):
    lut = np.full(256, UNKNOWN, dtype=np.uint8)
    for code, cls in WORLDCOVER_CLASSES.items():
        lut[code] = cls
    return lut[data]


def read_edition_classes(bbox_l93):
    """(classes, transform) de l'edition sur la bbox, None si elle deborde."""
    c = component("landcover")
    if c is None:
        return None
    x0, y0, x1, y1 = c["bbox_l93"]
    b = bbox_l93
    if not (x0 <= b["xmin"] and y0 <= b["ymin"] and b["xmax"] <= x1 and b["ymax"] <= y1):
        return None
    with rasterio.open(file_path("landcover/landcover.tif")) as ds:
        win = from_bounds(b["xmin"], b["ymin"], b["xmax"], b["ymax"], ds.transform)
        win = win.round_offsets(op="floor").round_lengths(op="ceil")
        return ds.read(1, window=win), ds.window_transform(win)


def get_lake_mask(bbox_l93, target_shape, dst_transform):
    """Lacs BD TOPO sur la grille du MNT. None hors de l'edition : l'eau de WorldCover
    est fausse en altitude, on n'en fait pas un mur."""
    found = read_edition_classes(bbox_l93)
    if found is None:
        return None
    classes, transform = found
    lakes = (classes == LAKE).astype(np.uint8)
    return resample_to_grid(lakes, target_shape, transform, dst_transform, fill=0).astype(bool)


# -- fonctions ajoutees pour le pipeline integre --

def resample_to_grid(lc_cost, target_shape, src_transform=None,
                     dst_transform=None, fill=1):
    """Resample la grille landcover vers la grille MNT avec alignement spatial.
    Utilise rasterio.warp.reproject pour un calage geospatial exact."""
    if lc_cost.shape == target_shape:
        return lc_cost

    dst = np.full(target_shape, fill, dtype=lc_cost.dtype)
    reproject(
        source=lc_cost,
        destination=dst,
        src_transform=src_transform,
        src_crs=CRS_L93,
        dst_transform=dst_transform,
        dst_crs=CRS_L93,
        resampling=Resampling.nearest,
    )
    return dst


def get_landcover_cost(bbox_wgs84, bbox_l93, target_shape, dst_transform=None):
    """Multiplicateur d'occupation du sol sur la grille du MNT.
    dst_transform: transform de la grille MNT cible (pour alignement spatial).
    Leve en cas d'echec : c'est le pipeline qui decide (couche optionnelle)."""
    found = read_edition_classes(bbox_l93)
    if found is None:
        data, src_transform, src_crs = load_worldcover_windowed(bbox_wgs84)
        wc, transform = reproject_worldcover_l93(
            data, src_transform, src_crs, bbox_l93, bbox_wgs84)
        found = classes_from_worldcover(wc), transform
    resampled = resample_to_grid(build_landcover_cost(found[0]), target_shape,
                                 src_transform=found[1], dst_transform=dst_transform)
    logger.info("landcover cost ready: %s", resampled.shape)
    return resampled
