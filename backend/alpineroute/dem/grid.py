# choix des grilles d'un calcul raster sous un budget memoire : zone entiere en grossier, puis couloir fin

import logging
import math

import numpy as np
from rasterio.transform import Affine

from alpineroute.config import (
    COARSE_RESOLUTIONS, FINE_RESOLUTIONS, BBOX_MARGINS_M, CALC_MAX_MB,
    CALC_BASE_MB, CALC_MB_PER_MPX, CALC_MB_PER_MPX_HORIZON, RADIATION_DEM_RESOLUTION,
)
from alpineroute.utils import GridTooLargeError, l93_to_wgs84, wgs84_to_l93

logger = logging.getLogger(__name__)


def predict_mb(area_m2, resolution):
    """Pic memoire attendu du calcul (Mo). Les horizons vivent sur une grille a 5 m au plus fin :
    ils ne pesent que si la grille du calcul est aussi grossiere qu'eux."""
    per_mpx = CALC_MB_PER_MPX
    if resolution >= RADIATION_DEM_RESOLUTION:
        per_mpx += CALC_MB_PER_MPX_HORIZON
    return CALC_BASE_MB + per_mpx * area_m2 / resolution ** 2 / 1e6


def _area(b):
    return (b["xmax"] - b["xmin"]) * (b["ymax"] - b["ymin"])


def fit_grid(bbox_at, resolution=None):
    """bbox_at(marge, maille) -> bboxes. Garde la plus grande marge qui tient dans le budget, a la
    maille demandee ou, sans demande, a la plus fine de la passe grossiere. -> (bboxes, maille)"""
    for res in ([resolution] if resolution else COARSE_RESOLUTIONS):
        for margin in BBOX_MARGINS_M:
            bboxes = bbox_at(margin, res)
            mb = predict_mb(_area(bboxes["bbox_l93"]), res)
            if mb <= CALC_MAX_MB:
                logger.info("grille: maille %g m, marge %d m, ~%.0f Mo sur %d", res, margin, mb, CALC_MAX_MB)
                return bboxes, res
    if resolution:
        raise GridTooLargeError(f"Zone trop grande à {resolution:g} m : essayer une résolution plus "
                                "grossière, ou la laisser vide pour un choix automatique.")
    raise GridTooLargeError("Départ et arrivée trop éloignés pour un calcul hors sentier : "
                            "rapprocher les deux points.")


def fine_resolution(bbox_l93):
    """Maille la plus fine qui tient sur cette emprise, None si aucune."""
    for res in FINE_RESOLUTIONS:
        if predict_mb(_area(bbox_l93), res) <= CALC_MAX_MB:
            return res
    return None


def window_bboxes(window, transform):
    """Fenetre (lignes, colonnes) d'une grille -> bboxes au format de compute_bbox."""
    rows, cols = window
    x0, y1 = transform * (cols.start, rows.start)
    x1, y0 = transform * (cols.stop, rows.stop)
    lon0, lat0 = l93_to_wgs84(x0, y0)
    lon1, lat1 = l93_to_wgs84(x1, y1)
    return {"bbox_l93": {"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1},
            "bbox_wgs84": {"lon_min": lon0, "lat_min": lat0, "lon_max": lon1, "lat_max": lat1}}


def window_around(a, b, margin_m, align_m=10):
    """bboxes autour de deux points (lat, lon), calees sur align_m."""
    x, y = zip(*(wgs84_to_l93(lon, lat) for lat, lon in (a, b)))
    x0, y0 = (math.floor((min(v) - margin_m) / align_m) * align_m for v in (x, y))
    x1, y1 = (math.ceil((max(v) + margin_m) / align_m) * align_m for v in (x, y))
    return window_bboxes(np.s_[0:1, 0:1], Affine(x1 - x0, 0, x0, 0, y0 - y1, y1))
