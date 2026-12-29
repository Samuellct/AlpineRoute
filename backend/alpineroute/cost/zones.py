# rasterisation des zones utilisateur sur la grille de cout
# chaque zone = polygone GeoJSON + multiplicateur

import logging
import numpy as np
import shapely
from rasterio.features import rasterize
from shapely.geometry import shape
from pyproj import Transformer

from alpineroute.config import CRS_WGS84, CRS_L93, EXCLUDE_PERIMETER_M

logger = logging.getLogger(__name__)

# transformer WGS84 -> L93 (cache module-level)
_wgs_to_l93 = Transformer.from_crs(CRS_WGS84, CRS_L93, always_xy=True)


def _reproject_geojson(geojson_dict):
    """Reprojette un GeoJSON WGS84 -> L93 via shapely + pyproj."""
    geom = shape(geojson_dict)
    from shapely.ops import transform as shapely_transform
    return shapely_transform(_wgs_to_l93.transform, geom)


def usable(zone):
    """La zone donne une surface et un multiplicateur sur lesquels calculer ?"""
    try:
        mult = float(zone.get("cost_multiplier", 100.0))
        return 0 < mult < np.inf and shapely.make_valid(_reproject_geojson(zone["geojson"])).area > 0
    except Exception as e:
        logger.warning("zone '%s' inutilisable: %s", zone.get("name", "?"), e)
        return False


def zone_area(zones):
    """Emprise L93 commune a plusieurs zones ; une zone mal formee est sautee."""
    areas = []
    for z in zones:
        try:
            areas.append(shapely.make_valid(_reproject_geojson(z["geojson"])))
        except Exception as e:
            logger.warning("skip zone '%s': %s", z.get("name", "?"), e)
    return shapely.union_all(areas)


def is_forbidden(zone):
    return zone.get("zone_type") == "forbidden"


def exclude_rings(zones, start, end):
    """Contours [[lon, lat], ...] des zones interdites, pour valhalla qui les borne en perimetre cumule.
    Ce qui depasse est rattrape troncon par troncon."""
    rings, left = [], EXCLUDE_PERIMETER_M
    near = shapely.linestrings(np.c_[_wgs_to_l93.transform([start[1], end[1]], [start[0], end[0]])])
    found = [g for z in zones if is_forbidden(z) for g in shapely.get_parts(zone_area([z])) if g.geom_type == "Polygon"]
    for g in sorted(found, key=near.distance):
        if g.exterior.length <= left:
            left -= g.exterior.length
            x, y = g.exterior.coords.xy
            rings.append(np.c_[_wgs_to_l93.transform(x, y, direction="INVERSE")].tolist())
    return rings


def rasterize_user_zones(zones, transform, grid_shape, walls=False):
    """Rasterise les zones utilisateur en grille de multiplicateurs.
    zones: liste de dicts avec 'geojson' (WGS84) et 'cost_multiplier'. walls : une zone interdite vaut inf.
    Retourne array float32 (1.0 = neutre) ou None si pas de zones."""
    if not zones:
        return None

    # on part de 1.0 partout (neutre)
    result = np.ones(grid_shape, dtype=np.float32)

    for z in zones:
        try:
            geom_l93 = _reproject_geojson(z["geojson"])
            wall = walls and is_forbidden(z)
            mult = np.inf if wall else float(z.get("cost_multiplier", 100.0))

            # rasterise: 1 dans la zone, 0 dehors
            mask = rasterize(
                [(geom_l93, 1)],
                out_shape=grid_shape,
                transform=transform,
                fill=0,
                dtype=np.uint8,
                all_touched=wall,
            )
            # les zones se multiplient entre elles
            result[mask == 1] *= mult
            logger.info("zone '%s' rasterisee (mult=%.0f, %d px)",
                        z.get("name", "?"), mult, int(mask.sum()))
        except Exception as e:
            # zone mal formee -> on skip, pas de crash
            logger.warning("skip zone '%s': %s", z.get("name", "?"), e)

    return result
