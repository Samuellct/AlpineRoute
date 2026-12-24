# barrieres OSM : rivieres, canaux, autoroutes, falaises, ponts, gues

import logging

import numpy as np
from rasterio.features import rasterize

from alpineroute.config import (
    RIVER_BUFFER_M, CANAL_BUFFER_M, STREAM_BUFFER_M,
    BRIDGE_BUFFER_M, MOTORWAY_BUFFER_M, CLIFF_BUFFER_M,
)
from alpineroute.dem.edition import read_vector

logger = logging.getLogger(__name__)


def load_barriers(bbox_l93):
    """Cours d'eau, voies rapides, ponts, gues et falaises OSM de l'edition. Leve si zone non couverte."""
    gdf = read_vector("osm", "osm/barriers.fgb", bbox_l93)
    logger.info("barriers: %d ways", len(gdf))
    return gdf


# --- masks ---

def _rasterize_bool(geometries, buffer_m, transform, shape):
    """Buffer + rasterize une liste de geometries en masque bool."""
    if not geometries:
        return np.zeros(shape, dtype=bool)
    shapes = []
    for geom in geometries:
        b = geom.buffer(buffer_m)
        if not b.is_empty:
            shapes.append((b, 1))
    if not shapes:
        return np.zeros(shape, dtype=bool)
    arr = rasterize(shapes, out_shape=shape, transform=transform,
                    fill=0, dtype=np.uint8, all_touched=True)
    return arr.astype(bool)


def build_barrier_masks(gdf, transform, shape):
    """Construit barrier_mask et stream_mask a partir du GDF barriers.
    barrier_mask = rivieres + canaux + autoroutes, troue par ponts/gues.
    stream_mask = ruisseaux (penalite, pas blocage).
    cliff_mask = falaises, a part : le pipeline les ouvre la ou passe un sentier."""
    if len(gdf) == 0:
        return {
            "barrier_mask": np.zeros(shape, dtype=bool),
            "stream_mask": np.zeros(shape, dtype=bool),
            "cliff_mask": np.zeros(shape, dtype=bool),
        }

    # separer par type
    ww = gdf["waterway"].fillna("")
    hw = gdf["highway"].fillna("")
    br = gdf["bridge"].fillna("")
    fo = gdf["ford"].fillna("")

    cliffs = gdf[gdf["natural"] == "cliff"].geometry.tolist()
    rivers = gdf[ww == "river"].geometry.tolist()
    canals = gdf[ww == "canal"].geometry.tolist()
    streams = gdf[ww == "stream"].geometry.tolist()
    motorways = gdf[hw.isin(["motorway", "motorway_link", "trunk", "trunk_link"])].geometry.tolist()
    bridges = gdf[br == "yes"].geometry.tolist()
    fords = gdf[fo == "yes"].geometry.tolist()

    # barrieres
    barrier_mask = _rasterize_bool(rivers, RIVER_BUFFER_M, transform, shape)
    barrier_mask |= _rasterize_bool(canals, CANAL_BUFFER_M, transform, shape)
    barrier_mask |= _rasterize_bool(motorways, MOTORWAY_BUFFER_M, transform, shape)

    # passages (ponts + gues)
    passage_mask = _rasterize_bool(bridges, BRIDGE_BUFFER_M, transform, shape)
    passage_mask |= _rasterize_bool(fords, BRIDGE_BUFFER_M, transform, shape)
    barrier_mask &= ~passage_mask

    # ruisseaux
    stream_mask = _rasterize_bool(streams, STREAM_BUFFER_M, transform, shape)

    cliff_mask = _rasterize_bool(cliffs, CLIFF_BUFFER_M, transform, shape)

    n_barrier = np.sum(barrier_mask)
    n_stream = np.sum(stream_mask)
    logger.info("barriers: %d px blocked, %d px stream, %d rivers, %d streams, %d bridges, %d cliffs",
                n_barrier, n_stream, len(rivers), len(streams), len(bridges), len(cliffs))
    return {"barrier_mask": barrier_mask, "stream_mask": stream_mask, "cliff_mask": cliff_mask}


# --- wrapper pipeline ---

def get_barrier_masks(bbox_l93, transform, shape):
    """Pipeline complet barriers: lecture -> build masks.
    Leve si echec (couche optionnelle, geree par le pipeline)."""
    gdf = load_barriers(bbox_l93)
    masks = build_barrier_masks(gdf, transform, shape)
    logger.info("barrier masks ready: %s", shape)
    return masks
