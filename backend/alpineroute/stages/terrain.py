# etage 2 : terrain (MNT, derivees, couches)

import logging

import numpy as np

from alpineroute.alpine.segments import load_segments_for_bbox, merge_trail_layers, rasterize_segments
from alpineroute.cost.barriers import get_barrier_masks
from alpineroute.cost.cache import cost_cache_key, get_cached_cost, save_cost_cache
from alpineroute.cost.glacier import get_glacier_mask
from alpineroute.cost.landcover import get_lake_mask, get_landcover_cost
from alpineroute.cost.surface import build_terrain_base
from alpineroute.cost.trails import get_trail_cost
from alpineroute.dem.download import get_dem
from alpineroute.dem.edition import has_terrain, read_terrain
from alpineroute.dem.terrain import compute_roughness, compute_slope_aspect
from alpineroute.routing.check import beyond_grade
from alpineroute.stages.context import TerrainBundle, _optional_layer

logger = logging.getLogger(__name__)


def _osm_layers(ctx, bbox_l93, transform, shape, glacier_mask=None):
    """Sentiers, obstacles OSM et segments enregistres, toujours frais (hors cache)."""
    ctx.progress("osm", 0)
    trail_cost = _optional_layer("osm_trails", ctx.degraded, get_trail_cost,
                                 bbox_l93, transform, shape, max_grade=ctx.trail_max_grade)
    if trail_cost is None:
        logger.warning("ATTENTION: trail_cost=None, aucun sentier OSM ne sera utilise pour le pathfinding")
    ctx.progress("osm", 0.5)
    barrier_masks = _optional_layer("osm_barriers", ctx.degraded, get_barrier_masks,
                                    bbox_l93, transform, shape)
    ctx.progress("osm", 0.8)

    segments_loaded, glacier_trail, ferrata, segment_cells = False, None, None, None
    try:
        segments = load_segments_for_bbox(bbox_l93)
        if ctx.profile is not None and not ctx.free:
            # une course au-dessus du profil n'attire pas le trace : elle compte comme du terrain nu
            segments = [s for s in segments if not (s["grade"] and beyond_grade(s["grade"], ctx.profile))]
        if ctx.profile is not None and not getattr(ctx.profile, "climbing", False):
            iron = [s for s in segments if s["segment_type"] == "via_ferrata"]
            if ctx.free and iron:
                ferrata = rasterize_segments(iron, transform, shape, resolution=ctx.resolution) < 1.0
            elif iron:
                segments = [s for s in segments if s not in iron]
        if segments:
            seg_cost = rasterize_segments(segments, transform, shape, resolution=ctx.resolution)
            if glacier_mask is not None and any(s["drawn"] for s in segments):
                # dessinee sur la glace, une trace n'attire pas le calcul : personne ne l'a relevee
                seen = [s for s in segments if not s["drawn"]]
                seg_cost = np.where(glacier_mask, rasterize_segments(seen, transform, shape, resolution=ctx.resolution), seg_cost)
            segment_cells = seg_cost < 1.0
            if trail_cost is not None:
                segment_cells &= trail_cost >= 1.0
            if glacier_mask is not None:
                glacier_trail = glacier_mask & segment_cells
            trail_cost = merge_trail_layers(trail_cost, seg_cost)
            segments_loaded = True
            logger.info("segments terrain: %d segments merged", len(segments))
    except Exception as e:
        logger.warning("segments terrain echec (non bloquant): %s", e)
        ctx.degrade("segments")

    lakes = _optional_layer("landcover", ctx.degraded, get_lake_mask, bbox_l93, shape, transform)
    if barrier_masks is None and lakes is not None:
        barrier_masks = {k: np.zeros(shape, dtype=bool)
                         for k in ("barrier_mask", "stream_mask", "cliff_mask")}
    if barrier_masks is not None:
        # un sentier connu ouvre tous les murs : echelles, digues, et 1 pont sur 4 sans tag bridge
        walls = barrier_masks["barrier_mask"] | barrier_masks["cliff_mask"]
        if lakes is not None:
            walls = walls | lakes
        if trail_cost is not None:
            walls = walls & ~(trail_cost < 1.0)
        barrier_masks["barrier_mask"] = walls
    ctx.progress("osm", 1.0)
    return trail_cost, barrier_masks, segments_loaded, glacier_trail, ferrata, segment_cells


def _terrain_from_cache(ctx, cached, cache_key):
    meta = cached["metadata"]
    logger.info("cost cache hit: key=%s, shape=%s, res=%.0fm",
                cache_key, meta.get("shape"), meta.get("resolution", 0))
    # sauter les etapes deja dans le cache
    for skip_step in ("dem", "terrain", "worldcover", "glacier"):
        ctx.progress(skip_step, 1.0)
    dem_info = {"source": meta.get("dem_source", "unknown"),
                "native_res_m": meta.get("dem_native_res_m"),
                "absent": meta.get("dem_absent", 0), "expected": meta.get("dem_expected", 0)}
    return dict(dem=cached["dem"], transform=cached["transform"], dem_info=dem_info,
                slope=cached["slope_deg"], base=cached["cached_base"],
                nodata_mask=cached["nodata_mask"], glacier_mask=cached["glacier_mask"],
                coarse=cached.get("coarse"))


def _load_dem(ctx, bbox_l93, bbox_wgs84):
    ctx.progress("dem", 0)
    ready = read_terrain(bbox_l93, ctx.resolution)
    if ready is not None:
        ctx.progress("dem", 1.0)
        logger.info("MNT de l'edition: %s (%.1f MP)", ready["dem"].shape, ready["dem"].size / 1e6)
        if ready["coarse"].all():
            return ready, {"source": "copernicus_30m", "native_res_m": 30.0}
        return ready, {"source": "lidar_hd", "native_res_m": 1.0}
    got = get_dem(bbox_l93, resolution=ctx.resolution,
                  progress_callback=ctx.progress.dem_callback(), bbox_wgs84=bbox_wgs84)
    ctx.progress("dem", 1.0)
    if got.missing:
        ctx.degrade("relief")
    logger.info("MNT chargé: %s (%.1f MP), source %s", got.dem.shape, got.dem.size / 1e6, got.source)
    coarse = np.full(got.dem.shape, got.source == "copernicus_30m")
    return ({"dem": got.dem, "transform": got.transform, "coarse": coarse,
             "roughness": None, "slope": None, "aspect": None},
            {"source": got.source, "native_res_m": got.native_res_m, "absent": got.absent, "expected": got.expected})


def _glacier_layer(ctx, bbox_l93, transform, shape):
    ctx.progress("glacier", 0)
    mask = _optional_layer("glacier", ctx.degraded, get_glacier_mask, bbox_l93, transform, shape)
    if mask is not None:
        n_gl = int(mask.sum())
        logger.info("glacier mask: %d px (%.1f%%)", n_gl, 100 * n_gl / mask.size)
    ctx.progress("glacier", 1.0)
    return mask


def _terrain_from_scratch(ctx, bbox_l93, bbox_wgs84, cache_key):
    """Cache miss : MNT, derivees, landcover, glacier. Les couches OSM
    sont chargees ici aussi car une couche en panne interdit l'ecriture du cache."""
    logger.info("cost cache miss: key=%s, calcul complet", cache_key)
    relief, dem_info = _load_dem(ctx, bbox_l93, bbox_wgs84)
    dem, transform = relief["dem"], relief["transform"]

    ctx.progress("terrain", 0)
    slope = relief["slope"]
    if slope is None:
        slope, _ = compute_slope_aspect(dem, ctx.resolution)
    ctx.progress("terrain", 0.7)
    roughness = relief["roughness"]
    if roughness is None:
        roughness = compute_roughness(dem, ctx.resolution)
    ctx.progress("terrain", 1.0)

    ctx.progress("worldcover", 0)
    landcover = _optional_layer("landcover", ctx.degraded, get_landcover_cost,
                                bbox_wgs84, bbox_l93, dem.shape, dst_transform=transform)
    ctx.progress("worldcover", 1.0)

    glacier_mask = _glacier_layer(ctx, bbox_l93, transform, dem.shape)

    osm = _osm_layers(ctx, bbox_l93, transform, dem.shape, glacier_mask)

    ctx.progress("cost", 0)
    base, nodata_mask = build_terrain_base(slope, roughness, glacier_mask, landcover)
    coarse = relief["coarse"] if relief["coarse"].any() else None
    # pas de cache si une couche manque (sinon la panne reste figee 90 j)
    if ctx.degraded:
        logger.warning("cost cache non ecrit, couches degradees: %s", ctx.degraded)
    else:
        save_cost_cache(cache_key, base, slope, dem, glacier_mask,
                        nodata_mask, transform, bbox_l93, ctx.resolution,
                        extra_meta={"dem_source": dem_info["source"],
                                    "dem_native_res_m": dem_info["native_res_m"],
                                    "dem_absent": dem_info.get("absent", 0), "dem_expected": dem_info.get("expected", 0)}, coarse=coarse)
    layers = dict(dem=dem, transform=transform, dem_info=dem_info, slope=slope, base=base,
                  nodata_mask=nodata_mask, glacier_mask=glacier_mask, coarse=coarse)
    return layers, osm


def build_terrain(ctx, bbox_l93, bbox_wgs84):
    """Etage 2 : MNT et couches, depuis le cache de cout si possible. -> TerrainBundle"""
    ctx.progress("cache", 0)
    cache_key = cost_cache_key(bbox_l93, ctx.resolution)
    cached = get_cached_cost(cache_key)
    ctx.progress("cache", 1.0)

    if cached is not None:
        layers = _terrain_from_cache(ctx, cached, cache_key)
        osm = _osm_layers(ctx, bbox_l93, layers["transform"], layers["dem"].shape, layers["glacier_mask"])
        ctx.progress("cost", 0)
    else:
        layers, osm = _terrain_from_scratch(ctx, bbox_l93, bbox_wgs84, cache_key)

    # resolution reelle = la plus grossiere entre la grille et la donnee source
    # (Copernicus reechantillonne a 1 m reste du 30 m)
    dem_info = layers["dem_info"]
    native_res = dem_info.get("native_res_m")
    dem_res = max(ctx.resolution, native_res) if native_res else ctx.resolution
    if dem_info["source"] == "copernicus_30m" and not has_terrain(bbox_l93):
        ctx.coarse_outside = True
    if ctx.coarse_outside and not any(w["code"] == "dem_fallback" for w in ctx.warnings):
        ctx.warnings.append({
            "code": "dem_fallback",
            "message": "Pas de Lidar HD IGN sur cette zone : relief Copernicus 30 m, bien moins détaillé.",
        })
    if dem_info.get("absent") and not any(w["code"] == "relief_incomplete" for w in ctx.warnings):
        ctx.warnings.append({
            "code": "relief_incomplete",
            "message": f"Relief incomplet : {dem_info['absent']} km² sur {dem_info['expected']} sans relief IGN, aucun hors sentier n'y est cherché.",
        })
    trail_cost, barrier_masks, segments_loaded, glacier_trail, ferrata, segment_cells = osm
    return TerrainBundle(bbox_l93=bbox_l93, bbox_wgs84=bbox_wgs84, dem_res=dem_res,
                         trail_cost=trail_cost, barrier_masks=barrier_masks,
                         segments_loaded=segments_loaded, glacier_trail=glacier_trail, ferrata=ferrata, segment_cells=segment_cells,
                         **layers)
