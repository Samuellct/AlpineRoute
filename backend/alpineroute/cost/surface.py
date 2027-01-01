# surface de cout : secondes par metre a plat pour chaque cellule (inf = mur)
# la pente de marche n'est pas ici, elle depend du sens : le moteur l'applique le long de chaque pas

import logging

import numpy as np

from alpineroute.config import (
    FLAT_SPEED_KMH, GLACIER_AVOIDANCE, NODATA_VALUE, ROUGHNESS_PER_M,
    HILLSLOPE_OFF_TRAIL, HILLSLOPE_ON_TRAIL,
)

logger = logging.getLogger(__name__)

FLAT_S_PER_M = 3.6 / FLAT_SPEED_KMH


def hillslope_factor(slope_deg, on_trail=False):
    """Ralentissement d'un versant raide, meme en traversee (Wood et al. 2023)."""
    k = HILLSLOPE_ON_TRAIL if on_trail else HILLSLOPE_OFF_TRAIL
    return np.exp(k * slope_deg, dtype=np.float32)


def roughness_factor(roughness):
    """Allure ralentie par les asperites (rugosite en m)."""
    return (1.0 + ROUGHNESS_PER_M * roughness).astype(np.float32)


def build_terrain_base(slope, roughness, glacier_mask=None, landcover_cost=None):
    """Hors sentier (ce que garde le cache). -> (s/m a plat, nodata_mask)"""
    nodata_mask = (slope == NODATA_VALUE) | np.isnan(slope)
    base = (FLAT_S_PER_M * hillslope_factor(np.where(nodata_mask, 0, slope))
            * roughness_factor(np.where(nodata_mask, 0, roughness)))
    if landcover_cost is not None:
        # le sol sous un glacier n'est pas mesure, seul l'evitement du glacier compte
        base *= landcover_cost if glacier_mask is None else np.where(glacier_mask, 1.0, landcover_cost)
    if glacier_mask is not None:
        base[glacier_mask] *= GLACIER_AVOIDANCE
    logger.info("base: %s, valid=%d px", base.shape, np.sum(~nodata_mask))
    return base.astype(np.float32), nodata_mask


def compose_cost(base, slope, nodata_mask, trail_cost=None, glacier_trail=None, neutral=None):
    """Base + sentiers. -> s/m a plat, inf = mur.
    neutral : glacier que le marcheur n'evite pas, le surcout garde dans la base y est retire.
    Sur un sentier connu ni glacier, ni rugosite, ni occupation du sol.
    glacier_trail : segments enregistres sur glacier, l'evitement du glacier y reste."""
    cost = base.copy()
    if neutral is not None:
        cost[neutral] /= GLACIER_AVOIDANCE
    if trail_cost is not None:
        on = trail_cost < 1.0
        cost[on] = FLAT_S_PER_M * hillslope_factor(slope[on], on_trail=True) * trail_cost[on]
    if glacier_trail is not None:
        cost[glacier_trail] *= GLACIER_AVOIDANCE
    cost[nodata_mask] = np.inf
    return cost
