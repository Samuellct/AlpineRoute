# choix de la grille d'un calcul raster : maille et marge, sous un budget memoire

import logging

from alpineroute.config import (
    AUTO_RESOLUTIONS, BBOX_MARGINS_M, CALC_MAX_MB, CALC_ANISO_MAX_MB,
    CALC_BASE_MB, CALC_MB_PER_MPX, CALC_MB_PER_MPX_ANISO, CALC_MB_PER_MPX_HORIZON,
    RADIATION_DEM_RESOLUTION,
)
from alpineroute.utils import GridTooLargeError

logger = logging.getLogger(__name__)


def budget_mb(anisotropic):
    return CALC_ANISO_MAX_MB if anisotropic else CALC_MAX_MB


def predict_mb(area_m2, resolution, anisotropic=False):
    """Pic memoire attendu du calcul (Mo). Les horizons vivent sur une grille a 5 m au plus fin :
    ils ne pesent que si la grille du calcul est aussi grossiere qu'eux."""
    mpx = area_m2 / resolution ** 2 / 1e6
    per_mpx = CALC_MB_PER_MPX_ANISO if anisotropic else CALC_MB_PER_MPX
    if resolution >= RADIATION_DEM_RESOLUTION:
        per_mpx += CALC_MB_PER_MPX_HORIZON
    return CALC_BASE_MB + per_mpx * mpx


def _area(bbox_l93):
    return (bbox_l93["xmax"] - bbox_l93["xmin"]) * (bbox_l93["ymax"] - bbox_l93["ymin"])


def fit_grid(bbox_at, resolution=None, anisotropic=False):
    """bbox_at(marge, maille) -> bboxes. Garde la plus grande marge qui tient dans le budget, a la
    maille demandee ou, sans demande, a la plus fine possible. -> (bboxes, maille)"""
    budget = budget_mb(anisotropic)
    for res in ([resolution] if resolution else AUTO_RESOLUTIONS):
        for margin in BBOX_MARGINS_M:
            bboxes = bbox_at(margin, res)
            mb = predict_mb(_area(bboxes["bbox_l93"]), res, anisotropic)
            if mb <= budget:
                logger.info("grille: maille %g m, marge %d m, ~%.0f Mo sur %d", res, margin, mb, budget)
                return bboxes, res
    if resolution:
        raise GridTooLargeError(f"Zone trop grande à {resolution:g} m : essayer une résolution plus "
                                "grossière, ou la laisser vide pour un choix automatique.")
    raise GridTooLargeError("Départ et arrivée trop éloignés pour un calcul hors sentier : "
                            "rapprocher les deux points.")
