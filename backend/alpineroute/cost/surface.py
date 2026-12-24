# surface de cout multi-criteres

import numpy as np
import logging

from alpineroute.config import (
    NODATA_VALUE,
    TOBLER_BASE_SPEED_KMH, TOBLER_OPTIMAL_GRADIENT,
    GRADIENT_CLIP,
    STEEP_ONSET_DEG, STEEP_FULL_DEG, STEEP_MAX_MULTIPLIER,
    HYPOXIA_ALTITUDE_THRESHOLD, HYPOXIA_MODERATE_THRESHOLD,
    HYPOXIA_RATE_MODERATE, HYPOXIA_RATE_ACCLIMATIZED,
    HYPOXIA_RATE_NOT_ACCLIMATIZED, HYPOXIA_MIN_CAPACITY,
    ASPECT_SUMMER_MONTHS, ASPECT_SOUTH_PENALTY_MAX,
    ASPECT_SOUTH_SLOPE_THRESHOLD, ASPECT_SOUTH_ALTITUDE_THRESHOLD,
    ASPECT_NORTH_PENALTY_MAX, ASPECT_NORTH_SLOPE_THRESHOLD,
    GLACIER_COST_FLAT, GLACIER_COST_MODERATE,
    GLACIER_COST_STEEP, GLACIER_COST_VERY_STEEP,
    ROUGHNESS_CUT, ROUGHNESS_SCALE,
    HILLSLOPE_ONSET_DEG, HILLSLOPE_SCALE,
)

logger = logging.getLogger(__name__)


# -- facteur pente (Tobler)

def compute_slope_cost(slope_deg):
    """Tobler hiking function hors-sentier."""
    slope_rad = np.radians(np.clip(slope_deg, 0, 89.9))
    gradient = np.tan(slope_rad)
    gradient = np.clip(gradient, -GRADIENT_CLIP, GRADIENT_CLIP)

    v = TOBLER_BASE_SPEED_KMH * np.exp(
        -3.5 * np.abs(gradient + TOBLER_OPTIMAL_GRADIENT)
    )
    v = np.maximum(v, 0.01)

    # normalise: cout=1.0 sur terrain plat
    v_flat = TOBLER_BASE_SPEED_KMH * np.exp(
        -3.5 * TOBLER_OPTIMAL_GRADIENT
    )
    cost = v_flat / v

    # penalite progressive pr les pentes
    steep_factor = np.where(
        slope_deg > STEEP_ONSET_DEG,
        1.0 + (STEEP_MAX_MULTIPLIER - 1.0) * np.clip(
            (slope_deg - STEEP_ONSET_DEG) / (STEEP_FULL_DEG - STEEP_ONSET_DEG),
            0, 1),
        1.0,
    )
    cost *= steep_factor

    return cost.astype(np.float32)


# -- facteur altitude / hypoxie

def compute_altitude_cost(elevation, acclimatized=True):
    """Penalite hypoxie: legere 1500-2500m, forte au-dessus."""
    rate_high = HYPOXIA_RATE_ACCLIMATIZED if acclimatized else HYPOXIA_RATE_NOT_ACCLIMATIZED

    # palier 1: 1500-2500m (cst gérées ds le config.py)
    elev_moderate = np.clip(elevation, HYPOXIA_ALTITUDE_THRESHOLD, HYPOXIA_MODERATE_THRESHOLD)
    reduction_moderate = (elev_moderate - HYPOXIA_ALTITUDE_THRESHOLD) * HYPOXIA_RATE_MODERATE / 1000.0

    # palier 2: >2500m
    reduction_high = np.maximum(0, (elevation - HYPOXIA_MODERATE_THRESHOLD) * rate_high / 1000.0)

    reduction = reduction_moderate + reduction_high
    capacity = np.maximum(1.0 - reduction, HYPOXIA_MIN_CAPACITY)
    return (1.0 / capacity).astype(np.float32)


# -- facteur aspect / saison

def compute_aspect_cost(aspect_deg, slope_deg, elevation, month=7):
    """Penalite orientation/saison. Faces sud en ete, nord en hiver."""
    cost = np.ones_like(slope_deg, dtype=np.float32)
    valid = (aspect_deg != NODATA_VALUE) & ~np.isnan(aspect_deg)

    if month in ASPECT_SUMMER_MONTHS:
        south_exp = np.cos(np.radians(aspect_deg - 180.0))
        penalty = 1.0 + ASPECT_SOUTH_PENALTY_MAX * np.maximum(south_exp, 0)
        mask = (valid
                & (slope_deg > ASPECT_SOUTH_SLOPE_THRESHOLD)
                & (elevation > ASPECT_SOUTH_ALTITUDE_THRESHOLD))
        cost = np.where(mask, penalty, cost)
    else:
        north_exp = np.cos(np.radians(aspect_deg))
        penalty = 1.0 + ASPECT_NORTH_PENALTY_MAX * np.maximum(north_exp, 0)
        mask = valid & (slope_deg > ASPECT_NORTH_SLOPE_THRESHOLD)
        cost = np.where(mask, penalty, cost)

    return cost


# -- facteur glacier

def compute_glacier_cost(glacier_mask, slope_deg):
    """Surcout glacier en 4 niveaux selon la pente."""
    if glacier_mask is None:
        return np.ones_like(slope_deg, dtype=np.float32)

    cost = np.ones_like(slope_deg, dtype=np.float32)
    cost = np.where(glacier_mask & (slope_deg < 10), GLACIER_COST_FLAT, cost)
    cost = np.where(glacier_mask & (slope_deg >= 10) & (slope_deg < 20),
                    GLACIER_COST_MODERATE, cost)
    cost = np.where(glacier_mask & (slope_deg >= 20) & (slope_deg < 30),
                    GLACIER_COST_STEEP, cost)
    cost = np.where(glacier_mask & (slope_deg >= 30), GLACIER_COST_VERY_STEEP, cost)
    return cost


# -- facteur rugosite

def compute_roughness_cost(roughness):
    """Cout rugosite: 1 + scale*TRI, clamp a 5m."""
    r = np.minimum(roughness, ROUGHNESS_CUT)
    return (1.0 + ROUGHNESS_SCALE * r).astype(np.float32)


# -- facteur hill slope (devers)

def compute_hillslope_cost(slope_deg):
    """Penalite devers: progressive au-dela de HILLSLOPE_ONSET_DEG."""
    return np.where(
        slope_deg > HILLSLOPE_ONSET_DEG,
        1.0 + HILLSLOPE_SCALE * (slope_deg - HILLSLOPE_ONSET_DEG) / 30.0,
        1.0,
    ).astype(np.float32)


# --- assemblage final ---
# un seul chemin pr le cache hit et le miss : base (ce que garde le cache) puis compose_cost

def _clean(dem, slope, aspect, roughness):
    nodata_mask = (slope == NODATA_VALUE) | np.isnan(slope)
    return (nodata_mask, np.where(nodata_mask, 0, slope), np.where(nodata_mask, 0, aspect),
            np.where(nodata_mask, 0, roughness), np.where(nodata_mask, 0, dem))


def _exposure(radiation_cost, aspect_clean, slope_clean, dem_clean, month):
    # radiation remplace aspect si dispo
    if radiation_cost is not None:
        return radiation_cost, "radiation"
    return compute_aspect_cost(aspect_clean, slope_clean, dem_clean, month), "aspect"


def build_terrain_base(dem, slope, aspect, roughness, glacier_mask,
                       month=7, acclimatized=True, landcover_cost=None, radiation_cost=None):
    """Facteurs hors pente et hors sentiers (ce que stocke le cache). -> (base, nodata_mask)"""
    nodata_mask, slope_c, aspect_c, rough_c, dem_c = _clean(dem, slope, aspect, roughness)
    f_exposure, _ = _exposure(radiation_cost, aspect_c, slope_c, dem_c, month)
    base = (compute_altitude_cost(dem_c, acclimatized)
            * f_exposure
            * compute_glacier_cost(glacier_mask, slope_c)
            * compute_roughness_cost(rough_c)
            * compute_hillslope_cost(slope_c))
    if landcover_cost is not None:
        # sur glacier le cout glacier suffit, sinon la neige du landcover compte 2 fois
        base *= landcover_cost if glacier_mask is None else np.where(glacier_mask, 1.0, landcover_cost)
    return base, nodata_mask


def compose_cost(base, slope, dem, nodata_mask, acclimatized=True, trail_cost=None,
                 anisotropic=False):
    """Base + Tobler + sentiers. -> (cost, base_cost) ; base_cost (sans Tobler) seulement en anisotrope.
    Sur un sentier connu seuls pente et altitude comptent (glacier, rugosite, landcover sautent)."""
    f_slope = compute_slope_cost(slope)
    cost = f_slope * base
    on_trail = f_alt = None
    if trail_cost is not None:
        on_trail = trail_cost < 1.0
        f_alt = compute_altitude_cost(dem, acclimatized)
        cost = np.where(on_trail, f_slope * f_alt * trail_cost, cost * trail_cost)
    cost[nodata_mask] = NODATA_VALUE

    base_cost = None
    if anisotropic:
        base_cost = base.copy()
        if trail_cost is not None:
            base_cost = np.where(on_trail, f_alt * trail_cost, base_cost * trail_cost)
        base_cost[nodata_mask] = np.inf
    return cost, base_cost


def build_cost_surface(dem, slope, aspect, roughness, glacier_mask,
                       month=7, acclimatized=True, landcover_cost=None,
                       trail_cost=None, radiation_cost=None):
    """Surface de cout complete. Retourne (cost, factors, nodata_mask)."""
    base, nodata_mask = build_terrain_base(dem, slope, aspect, roughness, glacier_mask,
                                           month, acclimatized, landcover_cost, radiation_cost)
    cost, _ = compose_cost(base, slope, dem, nodata_mask, acclimatized, trail_cost)

    # facteurs separes, pr l'affichage et les tests
    _, slope_c, aspect_c, rough_c, dem_c = _clean(dem, slope, aspect, roughness)
    f_exposure, exposure_label = _exposure(radiation_cost, aspect_c, slope_c, dem_c, month)
    factors = {
        "slope": compute_slope_cost(slope_c), "altitude": compute_altitude_cost(dem_c, acclimatized),
        exposure_label: np.array(f_exposure, copy=True),
        "glacier": compute_glacier_cost(glacier_mask, slope_c),
        "roughness": compute_roughness_cost(rough_c), "hillslope": compute_hillslope_cost(slope_c),
    }
    if landcover_cost is not None:
        factors["landcover"] = np.array(landcover_cost, copy=True)
    if trail_cost is not None:
        factors["trail"] = np.array(trail_cost, copy=True)
    for f in factors.values():
        f[nodata_mask] = NODATA_VALUE

    logger.info("cost surface: %s, valid=%d px", cost.shape, np.sum(~nodata_mask))
    return cost, factors, nodata_mask


def build_base_cost(dem, slope, aspect, roughness, glacier_mask,
                    month=7, acclimatized=True, landcover_cost=None,
                    trail_cost=None, radiation_cost=None):
    """Surface de cout sans le facteur pente Tobler (Dijkstra anisotrope, Tobler par arete)."""
    base, nodata_mask = build_terrain_base(dem, slope, aspect, roughness, glacier_mask,
                                           month, acclimatized, landcover_cost, radiation_cost)
    _, base_cost = compose_cost(base, slope, dem, nodata_mask, acclimatized, trail_cost,
                                anisotropic=True)
    return base_cost, nodata_mask
