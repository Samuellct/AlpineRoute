# pipeline integre -- chaine bout-en-bout de la requete au GeoJSON
# six etages : plan reseau -> terrain -> cout -> chemin -> assemblage -> sauvegarde
# terrain, cout et chemin passent deux fois : zone entiere a 5 m, puis couloir a 1 ou 2 m

import logging

from alpineroute.calc_scope import calc_scope
from alpineroute.config import DETOUR_HIKING_SLOWDOWN, DETOUR_MAX_SLOWDOWN, DETOUR_SERVED_M
from alpineroute.dem.edition import clamp_bbox
from alpineroute.dem.grid import fit_grid
from alpineroute.routing.network import data_mismatch
from alpineroute.routing.profile import MAX_GRADE, max_difficulty as profile_max_difficulty
from alpineroute.routing.summary import moving_hours, served_by_trails
from alpineroute.stages.assembly import _only_refused, _raster_out_of_profile, _with_refused, assemble
from alpineroute.stages.context import Ctx, ProgressReporter, _layers_warning
from alpineroute.stages.control import _control, _route_warnings, _summarize
from alpineroute.stages.features import _build_route_feature, _line, _route_is_usable
from alpineroute.stages.network_plan import _drop_gpx, _network_route_done, plan_network
from alpineroute.stages.path import _bridge_done, _raster_bridges, _raster_endpoints, _solve
from alpineroute.stages.persist import persist
from alpineroute.utils import RouteNotFoundError, compute_bbox

logger = logging.getLogger(__name__)


def _raster_route(ctx, plan, layers_out=None):
    req = ctx.req
    ctx.progress("bbox")
    if plan.valhalla_result is not None and plan.strategy == "raster":
        bridge = _raster_bridges(ctx, plan)
        if bridge is not None:
            return _bridge_done(ctx, *reversed(bridge))
        ctx.fallback("hybrid_bridge", "raster", "no_bridge")

    start, end = _raster_endpoints(ctx, plan)
    bboxes, res = fit_grid(
        lambda margin, r: clamp_bbox(compute_bbox(start, end, margin_m=margin), start, end, r),
        req.resolution)
    def solve():
        return _solve(ctx, bboxes, res, start, end, layers_out)
    try:
        p, paths = solve()
    except RouteNotFoundError:
        if plan.network is not None:
            plan.valhalla_result, plan.gpx_result = plan.network, None
            return _back_to_network(ctx, plan, "no_raster")
        found = None
        if ctx.closed:
            # d'abord le terrain non verifie ou interdit, en gardant la pente du profil
            ctx.opened = True
            ctx.fallback(plan.strategy, "unverified", "no_verified_route")
            try:
                found = solve()
            except RouteNotFoundError:
                pass
        if found is None:
            if ctx.profile is None:
                raise
            ctx.free = True
            ctx.fallback(plan.strategy, "out_of_profile", "no_route_in_profile")
            found = solve()
        p, paths = found
    ctx.progress("pathfinding", 1.0)
    if not ctx.free and _joined(plan) and _network_holds(ctx, plan, p, paths[0][0]):
        return _back_to_network(ctx, plan, "faster_than_raster")
    seen = len(ctx.warnings)
    result = assemble(ctx, plan, p.terrain, paths)
    if plan.strategy == "hybrid" and plan.network is not None and not ctx.free:
        # trace GPX prolongee hors sentier : meme comparaison qu'un detour
        mixed, net = moving_hours([result["route"]["geometry"]["coordinates"], _line(plan.network)])
        if net <= mixed * DETOUR_MAX_SLOWDOWN:
            del ctx.warnings[seen:]
            _drop_gpx(ctx, plan)
            return _raster_route(ctx, plan, layers_out)
    return _raster_out_of_profile(ctx, result) if ctx.free else result


def _joined(plan):
    return plan.strategy == "raster" and "access_m" in (plan.valhalla_result or {})


def _network_holds(ctx, plan, p, path):
    """Le reseau fait un detour : faut-il quand meme rester sur les sentiers ?"""
    feature, _ = _build_route_feature(path, p.terrain.dem, p.terrain.transform, None, p.resolution)
    line = feature["geometry"]["coordinates"]
    net, raster = moving_hours([_line(plan.valhalla_result), line])
    logger.info("detour: %.2f h par le reseau, %.2f h hors sentier", net, raster)
    if net <= raster * DETOUR_MAX_SLOWDOWN:
        return True
    if getattr(ctx.profile, "activity", "hiking") == "hiking":
        return net <= raster * DETOUR_HIKING_SLOWDOWN
    return served_by_trails(line, ctx.max_diff or MAX_GRADE, DETOUR_SERVED_M)


def _back_to_network(ctx, plan, reason):
    plan.strategy = "network"
    ctx.fallback("raster", "network", reason)
    return _network_route_done(ctx, plan)


def _run_pipeline(req, progress_callback=None, layers_out=None, keep_origins=False):
    profile = getattr(req, "profile", None)
    ctx = Ctx(req=req, start=(req.start_lat, req.start_lon), end=(req.end_lat, req.end_lon),
              profile=profile, max_diff=profile_max_difficulty(profile),
              progress=ProgressReporter(progress_callback))
    plan = plan_network(ctx)
    try:
        result = plan.done if plan.done is not None else _raster_route(ctx, plan, layers_out)
    except RouteNotFoundError:
        if plan.refused is None:
            raise
        result = _only_refused(plan)
    else:
        result = _with_refused(ctx, plan, result)
    if all(_route_is_usable(f) for f in result.get("routes") or [result.get("route")]):
        _control(ctx, result)
    _summarize(ctx, result)
    # une seule fois, quelle que soit la branche : ponts, raccords et traces GPX le perdaient en route
    result["degraded_layers"] = ctx.degraded
    if ctx.degraded:
        ctx.warnings.append(_layers_warning(ctx.degraded))
    if data_mismatch():
        ctx.warnings.append({"code": "data_mismatch",
                             "message": "Sentiers et moteur d'itinéraire de dates différentes : résultat à vérifier."})
    _route_warnings(ctx, result)
    if not keep_origins:
        for f in result.get("routes") or [result.get("route")]:
            if f:
                f["properties"].pop("origins", None)
    persist(ctx, result)
    ctx.progress("result", 1.0)
    if ctx.warnings:
        result["warnings"] = ctx.warnings
    # branche prise et pourquoi (dernier repli), pour le client et les journaux
    result["decision"] = {
        "branch": "out_of_profile" if result.get("status") == "out_of_profile" else result.get("strategy"),
        "reason": ctx.fallbacks[-1]["reason"] if ctx.fallbacks else "direct",
        "fallbacks": ctx.fallbacks,
    }
    logger.info("decision: %s (%s)", result["decision"]["branch"], result["decision"]["reason"])
    return result


def run_pipeline(req, progress_callback=None, layers_out=None, keep_origins=False):
    """Pipeline complet: coords -> GeoJSON result.
    req: RouteRequest (pydantic model)
    progress_callback(pct: int, step: str): pour SSE
    layers_out: dict rempli des grilles cout et altitude (calques dev), sinon rien n'est garde
    keep_origins: laisse properties.origins (origine de chaque point), pour le banc
    """
    with calc_scope():
        result = _run_pipeline(req, progress_callback, layers_out, keep_origins)
    # garde-fou : jamais de status ok avec une route vide
    if result.get("status") == "ok" and not _route_is_usable(result.get("route")):
        raise RouteNotFoundError("route vide ou nulle en sortie du pipeline")
    return result
