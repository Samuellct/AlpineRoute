# lecture + classification + rasterisation des sentiers OSM

import logging

import numpy as np
from rasterio.features import rasterize
from scipy.ndimage import binary_dilation

from alpineroute.config import (
    TRAIL_COST_MULTIPLIERS, TRAIL_BUFFER_M,
    TRAIL_PROXIMITY_BUFFER_M, TRAIL_PROXIMITY_PENALTY,
)
from alpineroute.dem.edition import read_vector

logger = logging.getLogger(__name__)


# --- lecture ---

def load_trails(bbox_l93):
    """Sentiers et routes OSM de l'edition dans la bbox (L93). Leve si zone non couverte."""
    gdf = read_vector("osm", "osm/trails.fgb", bbox_l93)
    logger.info("trails: %d ways", len(gdf))
    return gdf


# --- classification ---

def classify_trails(gdf):
    """Classification en 12 niveaux. Retourne GDF filtre (sans EXCLUDE/BARRIER/unclassified)."""
    if len(gdf) == 0:
        gdf = gdf.copy()
        gdf["trail_class"] = []
        gdf["trail_cost"] = []
        return gdf

    gdf = gdf.copy()
    gdf["trail_class"] = "unclassified"
    gdf["trail_cost"] = 1.0

    hw = gdf["highway"].fillna("")
    surface = gdf["surface"].fillna("")
    tracktype = gdf["tracktype"].fillna("")
    sac = gdf["sac_scale"].fillna("")
    foot = gdf["foot"].fillna("")
    access = gdf["access"].fillna("")

    # regles par priorite croissante (les dernieres ecrasent)
    # R12 - routes
    mask = hw.isin(["residential", "tertiary", "secondary", "service"])
    gdf.loc[mask, "trail_class"] = "road"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["road"]

    # R11 - sentiers generiques
    mask = hw.isin(["path", "footway"])
    gdf.loc[mask, "trail_class"] = "trail_default"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["trail_default"]

    # R10 - pistes degradees
    mask = (hw == "track") & tracktype.isin(["grade4", "grade5"])
    gdf.loc[mask, "trail_class"] = "track_soft"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["track_soft"]

    # R9 - T6
    mask = sac == "difficult_alpine_hiking"
    gdf.loc[mask, "trail_class"] = "trail_t6"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["trail_t6"]

    # R8 - T5
    mask = sac == "demanding_alpine_hiking"
    gdf.loc[mask, "trail_class"] = "trail_t5"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["trail_t5"]

    # R7 - T4
    mask = sac == "alpine_hiking"
    gdf.loc[mask, "trail_class"] = "trail_t4"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["trail_t4"]

    # R6 - T3
    mask = sac == "demanding_mountain_hiking"
    gdf.loc[mask, "trail_class"] = "trail_t3"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["trail_t3"]

    # R5 - T1/T2
    mask = sac.isin(["hiking", "mountain_hiking"])
    gdf.loc[mask, "trail_class"] = "trail_t1t2"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["trail_t1t2"]

    # R4 - pistes dures
    mask = (hw == "track") & tracktype.isin(["grade1", "grade2"])
    gdf.loc[mask, "trail_class"] = "gravel"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["gravel"]

    # R3 - surface revetu
    mask = surface.isin(["asphalt", "paved", "concrete"])
    gdf.loc[mask, "trail_class"] = "paved"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["paved"]

    # R2 - autoroutes -> BARRIER
    mask = hw.isin(["motorway", "motorway_link", "trunk", "trunk_link"])
    gdf.loc[mask, "trail_class"] = "BARRIER"
    gdf.loc[mask, "trail_cost"] = np.inf

    # R1 - interdit
    mask = (foot == "no") | (access == "private")
    gdf.loc[mask, "trail_class"] = "EXCLUDE"
    gdf.loc[mask, "trail_cost"] = np.nan

    # filtre: virer EXCLUDE, BARRIER, unclassified
    gdf = gdf[~gdf["trail_class"].isin(["EXCLUDE", "BARRIER", "unclassified"])]
    gdf = gdf.reset_index(drop=True)

    logger.info("classify: %d trails gardes", len(gdf))
    return gdf


# --- rasterisation ---

def _get_buffer_width(trail_class):
    if trail_class in ("road", "paved", "gravel"):
        return TRAIL_BUFFER_M["road"]
    elif trail_class in ("trail_t4", "trail_t5", "trail_t6"):
        return TRAIL_BUFFER_M["alpine"]
    else:
        return TRAIL_BUFFER_M["trail"]


def rasterize_trail_cost(gdf, transform, shape, resolution=1.0):
    """Rasterise les sentiers classes en raster float32 (1.0 = hors sentier).
    Ajoute une penalite de proximite: px proches d'un sentier mais hors = TRAIL_PROXIMITY_PENALTY."""
    if len(gdf) == 0:
        return np.ones(shape, dtype=np.float32)

    # buffer + tri par cout decroissant (le meilleur gagne via MergeAlg.replace)
    buffered = []
    for _, row in gdf.iterrows():
        w = _get_buffer_width(row["trail_class"])
        geom = row.geometry.buffer(w)
        if not geom.is_empty:
            buffered.append((geom, row["trail_cost"]))

    if not buffered:
        return np.ones(shape, dtype=np.float32)

    # tri decroissant: 1.0 rasterise en premier, 0.5 en dernier -> 0.5 ecrase
    buffered.sort(key=lambda x: x[1], reverse=True)

    result = rasterize(
        buffered,
        out_shape=shape,
        transform=transform,
        fill=1.0,
        dtype=np.float32,
        all_touched=True,
    )

    # penalite de proximite: hors-piste pres d'un sentier = cher
    on_trail = result < 1.0
    prox_px = max(1, int(TRAIL_PROXIMITY_BUFFER_M / resolution))
    struct = np.ones((prox_px * 2 + 1, prox_px * 2 + 1), dtype=bool)
    near_trail = binary_dilation(on_trail, structure=struct)
    off_near = near_trail & ~on_trail
    result[off_near] = TRAIL_PROXIMITY_PENALTY

    n_trail = np.sum(on_trail)
    n_prox = np.sum(off_near)
    pct = n_trail / result.size * 100
    logger.info("trail raster: %d sentiers, %d trail px (%.1f%%), %d proximity px",
                len(gdf), n_trail, pct, n_prox)
    return result


# --- wrapper pipeline ---

def get_trail_cost(bbox_l93, transform, shape, resolution=1.0):
    """Pipeline complet trails: lecture -> classify -> rasterize.
    Leve si echec (couche optionnelle, geree par le pipeline)."""
    gdf = load_trails(bbox_l93)
    gdf = classify_trails(gdf)
    raster = rasterize_trail_cost(gdf, transform, shape, resolution=resolution)
    logger.info("trail cost ready: %s", raster.shape)
    return raster


def get_trail_gdf(bbox_l93):
    """Retourne le GeoDataFrame classifie (lecture + classify).
    Pour le trail_graph. Retourne None si echec."""
    try:
        gdf = load_trails(bbox_l93)
        return classify_trails(gdf)
    except Exception as e:
        logger.warning("trail gdf echec: %s", e)
        return None
