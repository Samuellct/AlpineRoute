# etage 4 : chemin, zone entiere en grossier puis couloir a maille fine, et ponts

import logging
import math

import numpy as np

from alpineroute.config import (
    BRIDGE_BBOX_MARGIN_M, CORRIDOR_BUFFERS_M, FINE_RESOLUTIONS, NODATA_VALUE, WIDE_BUFFERS_M, WIDE_TRIES, WIDE_WALL_M,
)
from alpineroute.cost.steep import slope_limits
from alpineroute.dem.grid import fine_resolution, window_around, window_bboxes
from alpineroute.routing.hybrid import (
    apply_bridges, compute_raster_bridge, detect_detour_segments, valhalla_to_geojson_feature,
)
from alpineroute.routing.network import is_detour_excessive
from alpineroute.routing.pathfinding import corridor, run_alternatives, run_pathfinding, smooth, with_turns
from alpineroute.stages.context import RasterPass
from alpineroute.stages.surface import _block_glaciers, _block_steep, _close_unverified, build_cost, name_walls
from alpineroute.stages.terrain import build_terrain
from alpineroute.utils import RouteNotFoundError, haversine_km, wgs84_to_pixel

logger = logging.getLogger(__name__)


def _raster_endpoints(ctx, plan):
    h = plan.hybrid
    if plan.strategy != "hybrid" or h is None:
        return ctx.start, ctx.end
    rs, re_ = (h.point, ctx.end) if h.raster_starts_here else (ctx.start, h.point)
    logger.info("hybrid raster: start=(%.5f,%.5f) -> end=(%.5f,%.5f)", rs[0], rs[1], re_[0], re_[1])
    return rs, re_


def _keep_layers(layers_out, p):
    # calques dev du calcul : rattaches a l'appelant (le job), jamais en global
    if layers_out is not None:
        layers_out["cost"] = (np.where(np.isfinite(p.cost), p.cost, NODATA_VALUE), p.terrain.bbox_wgs84)
        layers_out["altitude"] = (p.terrain.dem, p.terrain.bbox_wgs84)


def raster_pass(ctx, bboxes, resolution, start, end):
    """Etages 2 et 3 sur une emprise, prets pour le moteur. -> RasterPass"""
    ctx.resolution = resolution
    logger.info("bbox L93: %s a %g m", bboxes["bbox_l93"], resolution)
    terrain = build_terrain(ctx, bboxes["bbox_l93"], bboxes["bbox_wgs84"])
    cost = build_cost(ctx, terrain)
    s_rc = wgs84_to_pixel(start[0], start[1], terrain.transform, cost.shape)[:2]
    e_rc = wgs84_to_pixel(end[0], end[1], terrain.transform, cost.shape)[:2]
    _block_glaciers(ctx, cost, terrain.glacier_mask, s_rc, e_rc)
    _block_steep(ctx, cost, terrain, s_rc, e_rc)
    _close_unverified(ctx, cost, terrain, s_rc, e_rc)
    if ctx.beyond_factor != 1.0:
        beyond = terrain.slope > slope_limits(ctx.profile)[0]
        cost[beyond if terrain.on_trail is None else beyond & ~terrain.on_trail] *= ctx.beyond_factor
    terrain.drop_cost_inputs()
    return RasterPass(terrain, cost, s_rc, e_rc, resolution)


def find_path(p, n_alternatives):
    """Etage 4 : chemin et variantes sur une grille. Consomme le cout. -> [(coords, cout, dt), ...]"""
    cost, p.cost = p.cost, None
    p.is_open = np.isfinite(cost)
    return run_alternatives(p.terrain.dem, cost, p.start_rc, p.end_rc, p.resolution, n_alternatives)


def _finer(window, origin, size, ratio):
    """Fenetre d'une grille grossiere -> (fenetre fine, indice grossier de chaque cellule fine)."""
    a = int((window.start - origin) * ratio)
    b = min(math.ceil((window.stop - origin) * ratio), size)
    idx = ((np.arange(a, b) + 0.5) / ratio).astype(int) + origin - window.start
    return slice(a, b), np.clip(idx, 0, window.stop - window.start - 1)


# la grille grossiere reste en memoire pendant la passe fine : MNT, sentiers, masques
COARSE_BYTES_PER_PX = 12


def _refine(ctx, coarse, paths, start, end, buffers=CORRIDOR_BUFFERS_M):
    """Refait chaque trace a maille fine dans un couloir autour du trace grossier, avec ses lacets, puis le lisse.
    -> (RasterPass, chemins), None si la maille fine ne tient pas ou n'apporte rien.
    Leve RouteNotFoundError si les murs vus de pres ferment tous les couloirs."""
    if coarse.terrain.dem_res > coarse.resolution:
        return None     # relief source plus grossier que la grille, rien a gagner
    shape = coarse.terrain.dem.shape
    for buffer_m in buffers:
        lanes = [corridor(c, shape, int(buffer_m / coarse.resolution)) for c, _, _ in paths]
        r0, c0 = (min(w[i].start for w, _ in lanes) for i in (0, 1))
        r1, c1 = (max(w[i].stop for w, _ in lanes) for i in (0, 1))
        # cale sur 10 m : 5 m n'est pas un multiple de 2 m
        r0, c0 = r0 // 2 * 2, c0 // 2 * 2
        r1, c1 = min(-(-r1 // 2) * 2, shape[0]), min(-(-c1 // 2) * 2, shape[1])
        bboxes = window_bboxes(np.s_[r0:r1, c0:c1], coarse.terrain.transform)
        res = fine_resolution(bboxes["bbox_l93"], held_mb=COARSE_BYTES_PER_PX * shape[0] * shape[1] / 1e6)
        if res is None:
            if buffer_m != buffers[-1] and buffers[0] > buffers[-1]:
                continue        # couloirs du plus large au plus etroit : le suivant tiendra peut-etre
            return None
        fine = raster_pass(ctx, bboxes, res, start, end)
        out = []
        for (rows, cols), near in lanes:
            # cellules fines de la fenetre du couloir, et la cellule grossiere de chacune
            (fr, ir), (fc, ic) = (_finer(w, o, n, coarse.resolution / res) for w, o, n in
                                  ((rows, r0, fine.cost.shape[0]), (cols, c0, fine.cost.shape[1])))
            lane = np.where(near[np.ix_(ir, ic)], fine.cost[fr, fc], np.inf)
            off = np.array([fr.start, fc.start])
            try:
                c, cost, dt = run_pathfinding(fine.terrain.dem[fr, fc], lane, tuple(fine.start_rc - off),
                                              tuple(fine.end_rc - off), res)
            except RouteNotFoundError:
                continue
            out.append(((fr, fc), lane, c, cost, dt))
        # tout le monde passe, ou dernier essai : on garde ce qui passe
        if len(out) == len(paths) or (out and buffer_m == buffers[-1]):
            # un relief a 30 m ne dit pas ou poser des lacets
            t = fine.terrain
            bent = with_turns([(t.dem[w], t.slope[w], lane, c, None if t.coarse is None else t.coarse[w])
                               for w, lane, c, _, _ in out], res)
            found = [(smooth(c, np.isfinite(lane), res) + (w[0].start, w[1].start), cost, dt)
                     for c, (w, lane, _, cost, dt) in zip(bent, out)]
            return fine, sorted(found, key=lambda x: x[1])
        logger.info("couloir de %d m: %d traces sur %d", buffer_m, len(out), len(paths))
    raise RouteNotFoundError("couloirs fermes a maille fine")


def _raster_bridges(ctx, plan):
    """Detour Valhalla : remplace les seuls troncons en detour par du raster. -> (feature, terrain) ou None"""
    vr = plan.valhalla_result
    try:
        detours = detect_detour_segments(vr)
        bridges = []
        for d in detours:
            # petite grille fine autour du pont, pas toute la zone
            bboxes = window_around(d["start"], d["end"], BRIDGE_BBOX_MARGIN_M)
            p = raster_pass(ctx, bboxes, FINE_RESOLUTIONS[0], d["start"], d["end"])
            bridges.append(compute_raster_bridge(d["start"], d["end"], p.cost, p.terrain.transform,
                                                 p.terrain.dem, p.resolution))
        if not any(br is not None for br in bridges):
            return None
        hybrid_coords = apply_bridges(vr, detours, bridges)
        if hybrid_coords is None:
            return None
        line = hybrid_coords["coords"]
        km = sum(haversine_km(*a, *b) for a, b in zip(line[:-1], line[1:]))
        if is_detour_excessive(km, ctx.start, ctx.end):
            return None     # un petit raccourci ne sauve pas un grand detour
    except Exception as e:
        logger.warning("ponts raster echec (fallback raster): %s", e)
        return None
    feature = valhalla_to_geojson_feature(hybrid_coords)
    feature["properties"]["strategy"] = "hybrid_bridge"
    feature["properties"]["n_bridges"] = hybrid_coords.get("n_bridges", 0)
    return feature, p.terrain


def _bridge_done(ctx, terrain, feature):
    ctx.progress("pathfinding", 1.0)
    ctx.progress("result", 0)
    layers_used = ["dem", "terrain", "valhalla"]
    if terrain.trail_cost is not None:
        layers_used.append("osm_trails")
    if terrain.segments_loaded:
        layers_used.append("segments")
    if terrain.glacier_mask is not None:
        layers_used.append("glacier")
    return {
        "status": "ok",
        "route": feature,
        "computation_time_s": 0,
        "strategy": "hybrid_bridge",
        "valhalla_available": True,
        "layers_used": layers_used,
        "dem_source": terrain.dem_info["source"],
        "dem_resolution_m": terrain.dem_res,
        "coverage": "full",
    }


def _solve(ctx, bboxes, resolution, start, end, layers_out=None):
    """Passe grossiere puis fine. -> (RasterPass, chemins)"""
    n_alt = ctx.req.n_alternatives
    two_passes = ctx.req.resolution is None
    try:
        p = raster_pass(ctx, bboxes, resolution, start, end)
        _keep_layers(layers_out, p)
        ctx.progress("pathfinding", 0)
        paths = find_path(p, n_alt)
        fine = _refine(ctx, p, paths, start, end) if two_passes else None
        if fine is not None:
            return fine
        ctx.resolution = p.resolution
        return p, [(smooth(c, p.is_open, p.resolution), cost, dt) for c, cost, dt in paths]
    except RouteNotFoundError:
        # deja tente avec le terrain verifie : le refaire rouvert doublait l'attente pour une alternative
        if not two_passes or ctx.opened and not ctx.free:
            raise
        return _through_walls(ctx, bboxes, resolution, start, end)


WALL_S_PER_M = 100.0    # un metre de mur vaut un detour de plus de 100 m


def _through_walls(ctx, bboxes, resolution, start, end):
    """Un passage etroit se perd sur la grille grossiere : on cherche ou les murs sont les plus minces, et on
    regarde la a maille fine. Leve RouteNotFoundError, avec l'obstacle, si c'est ferme pour de bon."""
    p = raster_pass(ctx, bboxes, resolution, start, end)
    shut = ~np.isfinite(p.cost)
    soft = np.where(shut, np.float32(WALL_S_PER_M), p.cost)
    blocked = None
    for _ in range(WIDE_TRIES):
        path, cost, dt = run_pathfinding(p.terrain.dem, soft, p.start_rc, p.end_rc, resolution)
        wall = path[shut[tuple(path.T)]]
        blocked = blocked or name_walls(ctx, p, path, shut)
        if len(wall) * resolution > WIDE_WALL_M:
            break       # rien d'etroit la-dedans
        logger.info("rien a %g m, couloir large autour de %d m de murs", resolution, len(wall) * resolution)
        try:
            fine = _refine(ctx, p, [(path, cost, dt)], start, end, WIDE_BUFFERS_M)
        except RouteNotFoundError:
            fine = None
        if fine is not None:
            return fine
        # ailleurs, la prochaine fois. Sans mur a 5 m, c'est tout le couloir qui trompe
        win, near = corridor(wall if len(wall) else path, shut.shape, int(WIDE_BUFFERS_M[-1] / resolution))
        soft[win][near & shut[win] if len(wall) else near] *= 10
    raise RouteNotFoundError("murs fermes a maille fine", blocked=blocked)
