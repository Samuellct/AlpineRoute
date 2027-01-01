# lecture + classification + rasterisation des sentiers OSM

import logging

import numpy as np
from rasterio.features import rasterize

from alpineroute.config import (
    TRAIL_COST_MULTIPLIERS, TRAIL_BUFFER_M,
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
    """Classification en 12 niveaux. Ne retire que les voies interdites au pieton, les autoroutes et les
    via ferrata (controlees a part)."""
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
    mask = hw.isin(["residential", "tertiary", "secondary", "primary", "service", "unclassified", "living_street", "pedestrian",
                    "cycleway", "road", "primary_link", "secondary_link", "tertiary_link"])
    gdf.loc[mask, "trail_class"] = "road"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["road"]

    # R11 - sentiers generiques
    mask = hw.isin(["path", "footway", "steps", "bridleway", "corridor"])
    gdf.loc[mask, "trail_class"] = "trail_default"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["trail_default"]

    # R10 - pistes, degradees ou sans indication (les dures passent plus bas)
    mask = hw == "track"
    gdf.loc[mask, "trail_class"] = "track_soft"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["track_soft"]

    # une echelle demande les mains : jamais mieux que T4
    mask = hw == "ladder"
    gdf.loc[mask, "trail_class"] = "trail_t4"
    gdf.loc[mask, "trail_cost"] = TRAIL_COST_MULTIPLIERS["trail_t4"]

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
    # foot l'emporte sur access, comme dans valhalla
    walk = foot.isin(["yes", "designated", "permissive", "official"])
    # access=no : pont effondre, eboulement, travaux. Sur une arete T5 / T6 il veut plutot dire "pas un sentier"
    # (traversee des domes de miage) : garde, choix d'auteur
    alpine = sac.isin(["demanding_alpine_hiking", "difficult_alpine_hiking"])
    closed = ((access == "private") | ((access == "no") & ~alpine)) & ~walk
    mask = foot.isin(["no", "private"]) | closed | ((hw == "cycleway") & ~walk)
    gdf.loc[mask, "trail_class"] = "EXCLUDE"
    gdf.loc[mask, "trail_cost"] = np.nan

    # filtre: virer EXCLUDE, BARRIER, unclassified
    gdf = gdf[~gdf["trail_class"].isin(["EXCLUDE", "BARRIER", "unclassified"])]
    gdf = gdf.reset_index(drop=True)

    logger.info("classify: %d trails gardes", len(gdf))
    return gdf


# --- rasterisation ---

TUNNEL_SURFACE_M = 50.0     # plus long, un tunnel n'ouvre rien en surface


def in_tunnel(gdf):
    """Masque des voies souterraines : le relief au-dessus n'est pas le leur."""
    return ~gdf["tunnel"].fillna("").isin(["", "no", "building_passage", "avalanche_protector"])


def _on_surface(gdf):
    """Sentiers a poser sur la grille : sans les longs tunnels, qui passeraient par-dessus la montagne."""
    if "tunnel" not in gdf.columns:
        return gdf      # edition d'avant : aucun tunnel dedans
    return gdf[~(in_tunnel(gdf) & (gdf.geometry.length > TUNNEL_SURFACE_M))]


def _get_buffer_width(trail_class):
    if trail_class in ("road", "paved", "gravel"):
        return TRAIL_BUFFER_M["road"]
    elif trail_class in ("trail_t4", "trail_t5", "trail_t6"):
        return TRAIL_BUFFER_M["alpine"]
    else:
        return TRAIL_BUFFER_M["trail"]


def rasterize_trail_cost(gdf, transform, shape):
    """Rasterise les sentiers classes en raster float32 (1.0 = hors sentier)."""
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

    n_trail = np.sum(result < 1.0)
    pct = n_trail / result.size * 100
    logger.info("trail raster: %d sentiers, %d trail px (%.1f%%)", len(gdf), n_trail, pct)
    return result


# --- wrapper pipeline ---

def get_trail_cost(bbox_l93, transform, shape, max_grade=None):
    """Pipeline complet trails: lecture -> classify -> rasterize.
    max_grade : un sentier plus difficile n'est plus un sentier, la pente du profil s'y applique.
    Leve si echec (couche optionnelle, geree par le pipeline)."""
    gdf = load_trails(bbox_l93)
    gdf = classify_trails(gdf)
    if max_grade is not None:
        gdf = gdf[~gdf["trail_class"].isin([f"trail_t{g}" for g in range(max_grade + 1, 7)])]
    raster = rasterize_trail_cost(_on_surface(gdf), transform, shape)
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
