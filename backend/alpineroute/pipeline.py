# pipeline integre -- chaine bout-en-bout de la requete au GeoJSON
# six etages : plan reseau -> terrain -> cout -> chemin -> assemblage -> sauvegarde
# terrain, cout et chemin passent deux fois : zone entiere a 5 m, puis couloir a 1 ou 2 m

import logging
from dataclasses import replace

from alpineroute import config
from alpineroute.calc_scope import calc_scope
from alpineroute.config import DETOUR_SERVED_M, VARIANT_MAX_SLOWDOWN
from alpineroute.dem.edition import clamp_bbox
from alpineroute.dem.grid import fit_grid
from alpineroute.routing import check, choice, segments
from alpineroute.routing.network import data_mismatch
from alpineroute.routing.profile import MAX_GRADE, max_difficulty as profile_max_difficulty
from alpineroute.routing.summary import moving_hours, served_by_trails
from alpineroute.stages.assembly import _raster_out_of_profile, add_route, assemble, only_course
from alpineroute.stages.context import Ctx, ProgressReporter, _layers_warning
from alpineroute.stages.control import _control, _route_warnings, _summarize, fits
from alpineroute.stages.features import _build_route_feature, _route_is_usable
from alpineroute.stages.network_plan import _network_route_done, _out_of_profile_done, _settle, course, plan_network
from alpineroute.stages.path import _bridge_done, _raster_bridges, _raster_endpoints, _solve
from alpineroute.stages.persist import persist
from alpineroute.utils import RouteNotFoundError, compute_bbox

logger = logging.getLogger(__name__)


def _raster_route(ctx, plan, layers_out=None, accept=None):
    """Hors sentier, seul ou au bout d'une route. accept(trace, candidat) : un chemin connu existe deja, faux = il reste
    devant et rien n'est rouvert hors profil. -> resultat, None si le chemin connu reste"""
    req = ctx.req
    ctx.progress("bbox")
    start, end = _raster_endpoints(ctx, plan)
    bboxes, res = fit_grid(
        lambda margin, r: clamp_bbox(compute_bbox(start, end, margin_m=margin), start, end, r),
        req.resolution)
    def solve():
        return _solve(ctx, bboxes, res, start, end, layers_out)
    try:
        p, paths = solve()
    except RouteNotFoundError:
        if accept is not None:
            return None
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
    if accept is not None:
        feature, _ = _build_route_feature(paths[0][0], p.terrain.dem, p.terrain.transform, None, p.resolution)
        if not accept(feature["geometry"]["coordinates"]):
            return None
    result = assemble(ctx, plan, p.terrain, paths)
    return _raster_out_of_profile(ctx, result) if ctx.free else result


def _bridged(ctx, plan):
    """Detour du reseau repare par un court passage hors sentier. -> Candidate ou None"""
    bridge = _raster_bridges(ctx, plan)
    if bridge is None:
        ctx.fallback("hybrid_bridge", "raster", "no_bridge")
        return None
    feature, terrain = bridge
    if not fits(ctx, feature):
        return None
    line = feature["geometry"]["coordinates"]
    km = {s["sac_scale"]: 0.0 for s in feature["properties"].get("sac_scale_segments") or []}
    for s in feature["properties"].get("sac_scale_segments") or []:
        km[s["sac_scale"]] += s["to_km"] - s["from_km"]
    return choice.Candidate("network", line, moving_hours([line])[0], choice.difficulty(km),
                            finish=lambda: _bridge_done(ctx, terrain, feature))


STEEP_NAME = "Hors sentier raide"


def _off_trail(ctx, plan, known, layers_out):
    """Hors sentier face aux chemins connus. -> (resultat, None) s'il passe devant, (resultat ou None, chemin connu) s'il
    cede parce qu'il grimpe, (None, None) s'il ne sert a rien"""
    ctx.resolution = ctx.req.resolution
    said, kept = len(ctx.warnings), (ctx.closed, ctx.opened)
    activity, grade = getattr(ctx.profile, "activity", "hiking"), ctx.max_diff or MAX_GRADE
    ahead = None

    def accept(line):
        nonlocal ahead
        off = choice.Candidate("offtrail", line, moving_hours([line])[0], climb_m=check.climb_m(line))
        logger.info("hors sentier: %.2f h dont %.0f m qui grimpent, chemins connus: %.2f h", off.hours, off.climb_m,
                    min(c.hours for c in known))
        ahead = choice.before_climb(off, known)
        if ahead is not None:
            return off.hours < ahead.hours      # plus rapide : montre a cote, sinon il n'apporte rien
        return choice.choose([*known, off], activity, lambda c: served_by_trails(c.line, grade, DETOUR_SERVED_M)) is off
    result = _raster_route(ctx, replace(plan, strategy="raster", hybrid=None, gpx_result=None), layers_out, accept)
    fine = result is not None and fits(ctx, result["route"])
    if fine and ahead is None:
        return result, None
    del ctx.warnings[said:]
    ctx.closed, ctx.opened = kept
    return (result if fine else None), ahead


def _complete_course(sub, work):
    """Bout hors sentier d'une trace GPX qui ne va pas jusqu'a l'arrivee, ou ne part pas du depart."""
    try:
        # sans variantes : une seule trace part a l'arbitre
        sub = replace(sub, req=sub.req.model_copy(update={"n_alternatives": 0}))
        return _raster_route(sub, work, accept=lambda line: True)
    except RouteNotFoundError:
        return None


def _network_done(ctx, plan, best):
    """Itineraire du reseau retenu : raccords refaits a maille fine si ce n'est deja fait."""
    if best.route is not plan.valhalla_result:
        best, _ = _settle(ctx, [best])
        plan.valhalla_result = best.route
    if plan.strategy != "network":
        ctx.fallback(plan.strategy, "network", "faster_than_raster")
        plan.strategy = "network"
    return _network_route_done(ctx, plan)


def _known_done(ctx, plan, best, found, off=None):
    """Chemin connu en premier. off : resultat hors sentier plus rapide mais qui grimpe, montre ensuite."""
    if best is found:
        result, said, falls = best.finish()
        ctx.warnings.extend(said)
        ctx.fallbacks.extend(falls)
        found = None
    elif best.route is None:
        result = best.finish()
    else:
        result = _network_done(ctx, plan, best)
    if off is not None:
        off["route"]["properties"]["variant_name"] = STEEP_NAME
        add_route(result, off["route"])
    return result, found


def _choose(ctx, plan, layers_out):
    """Un seul arbitre entre reseau, trace GPX et hors sentier. -> (resultat, course connue non retenue)"""
    found = course(ctx, plan, _complete_course)
    known = [*plan.nets, *([found] if found else [])]
    best = choice.on_paths(known)
    alpine = getattr(ctx.profile, "activity", "hiking") == "alpinism"
    if best is not None:
        stay = getattr(ctx.profile, "stay_on_trails", False)
        off_too = not stay and (plan.strategy == "raster" or best is found or (config.OFFTRAIL_ALWAYS and alpine))
        if off_too and plan.strategy == "raster" and plan.detour and best is not found:
            bridge = _bridged(ctx, plan)
            if bridge is not None:
                known.append(bridge)
                best = choice.on_paths(known)
                off_too = False
        off, ahead = _off_trail(ctx, plan, [c for c in known if not c.barred or c.walked], layers_out) if off_too else (None, None)
        if off is not None and ahead is None:
            return off, found
        return _known_done(ctx, plan, ahead or best, found, off)
    if plan.strategy == "out_of_profile" and found is None:
        return _out_of_profile_done(ctx, plan), None
    try:
        if plan.strategy == "out_of_profile":
            plan.strategy = "raster"
        if found and found.walked:
            off, ahead = _off_trail(ctx, plan, [found], layers_out)
            if ahead is not None:
                return _known_done(ctx, plan, ahead, found, off)
            if off is not None:
                return off, found
        return _raster_route(ctx, plan, layers_out), found
    except RouteNotFoundError:
        last = found.finish()[0]["route"] if found else plan.refused
        if last is None:
            raise
        if found:
            check.set_reason(last["properties"], "drawn", last["properties"].get("glacier_km") or 0)
        plan.refused = None
        return only_course(last), None


def _too_long(result, line):
    main = result.get("route")
    if main is None:
        return False
    main_h, h = moving_hours([main["geometry"]["coordinates"], line])
    return h > VARIANT_MAX_SLOWDOWN * main_h


def _add_courses(result, found, refused):
    """Apres le premier choix : la course connue non retenue, sous son nom, et la trace GPX hors profil."""
    if found is not None and found.name and not _too_long(result, found.line):
        feature = found.finish()[0]["route"]
        feature["properties"]["variant_name"] = found.name
        add_route(result, feature)
    if refused is not None and not _too_long(result, refused["geometry"]["coordinates"]):
        add_route(result, refused)


def _rank(result):
    """Place de chaque itineraire, 1 = premier de la liste. Rien d'autre n'est promis."""
    for i, f in enumerate(result.get("routes") or [result.get("route")]):
        if f:
            f["properties"]["rank"] = i + 1


def _describe(ctx, result):
    """Troncons types de chaque itineraire, et donnees sur lesquelles tout repose."""
    result["validity"] = segments.validity(ctx)
    for f in result.get("routes") or [result.get("route")]:
        if not _route_is_usable(f):
            continue
        # gardee avec chaque itineraire : l'historique et le GPX n'ont que lui
        f["properties"]["validity"] = result["validity"]
        try:
            segments.describe(f, ctx.profile, ctx.req.month, ctx.coarse_outside, trip_day=ctx.req.date, conditions=ctx.req.conditions)
        except Exception as e:
            logger.warning("troncons types impossibles: %s", e, exc_info=True)
            ctx.degrade("segments_typed")


def _run_pipeline(req, progress_callback=None, layers_out=None, keep_origins=False):
    profile = getattr(req, "profile", None)
    ctx = Ctx(req=req, start=(req.start_lat, req.start_lon), end=(req.end_lat, req.end_lon),
              profile=profile, max_diff=profile_max_difficulty(profile),
              progress=ProgressReporter(progress_callback))
    plan = plan_network(ctx)
    result, found = _choose(ctx, plan, layers_out)
    _add_courses(result, found, plan.refused)
    if all(_route_is_usable(f) for f in result.get("routes") or [result.get("route")]):
        _control(ctx, result)
    _summarize(ctx, result)
    _describe(ctx, result)
    # une seule fois, quelle que soit la branche : ponts, raccords et traces GPX le perdaient en route
    result["degraded_layers"] = ctx.degraded
    if ctx.degraded:
        ctx.warnings.append(_layers_warning(ctx.degraded))
    if data_mismatch():
        ctx.warnings.append({"code": "data_mismatch",
                             "message": "Sentiers et moteur d'itinéraire de dates différentes : résultat à vérifier."})
    _route_warnings(ctx, result)
    _rank(result)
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
