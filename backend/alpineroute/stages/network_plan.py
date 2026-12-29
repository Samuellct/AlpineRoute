# etage 1 : plan reseau (Valhalla, profil, raccords a pied, graphe GPX)

import logging
from dataclasses import replace

import numpy as np

from alpineroute.config import (
    DETOUR_CHECK_RATIO, ENDPOINT_CLEAR_M, GHOST_ROUTE_MIN_DISTANCE_KM, GLACIER_TOUCH_M, HYBRID_BBOX_MARGIN_M,
    JUNCTION_GAP_M, JUNCTION_RADIUS_M, JUNCTION_RESOLUTION_M, JUNCTION_STEEP_FACTOR, JUNCTION_STEEP_MAX_M,
    JUNCTION_TRACED_M, SNAP_MAX_DISTANCE_M, STEEP_DEG, VALHALLA_COVERAGE_BBOX, VALHALLA_DETOUR_THRESHOLD,
)
from alpineroute.cost.glacier import load_glaciers
from alpineroute.cost.steep import slope_limits, steep_passages
from alpineroute.cost.trails import get_trail_gdf
from alpineroute.cost.zones import exclude_rings
from alpineroute.dem.edition import clamp_bbox, has_terrain
from alpineroute.dem.grid import window_around
from alpineroute.routing import check
from alpineroute.routing.gpx_graph import route_via_gpx
from alpineroute.routing.hybrid import (
    assemble_gpx_route, find_network_entry, find_network_exit, reduce_bbox, valhalla_to_geojson_feature,
    with_access,
)
from alpineroute.routing.junction import best_pairs, reach
from alpineroute.routing.network import is_detour_excessive, valhalla_available, valhalla_route
from alpineroute.routing.profile import MAX_GRADE, route_with_profile, unchecked_km, via_ferrata_way_ids
from alpineroute.routing.summary import moving_hours
from alpineroute.routing.trail_graph import route_via_trail_graph
from alpineroute.routing.pathfinding import cells
from alpineroute.stages.context import (
    HybridLeg, NetworkPlan, ProgressReporter, _forbidden, _fr, _in_forbidden, _reasons_text, _user_zones,
)
from alpineroute.stages.features import _build_route_feature, _line, _out_of_profile_feature, _path_origins
from alpineroute.stages.path import _refine, raster_pass
from alpineroute.utils import RouteNotFoundError, ValhallaError, haversine_km, wgs84_to_l93

logger = logging.getLogger(__name__)


def _in_coverage(lat, lon):
    """Check si un point WGS84 est dans la bbox du PBF Valhalla."""
    w, s, e, n = VALHALLA_COVERAGE_BBOX
    return s <= lat <= n and w <= lon <= e


def _snap_ok(vr, start=True, end=True):
    if start and vr.get("snap_start_m", 0) > SNAP_MAX_DISTANCE_M:
        return False
    return not (end and vr.get("snap_end_m", 0) > SNAP_MAX_DISTANCE_M)


def _route_or_none(a, b, max_difficulty):
    try:
        return valhalla_route(a, b, max_difficulty=max_difficulty)
    except (ValhallaError, ValueError):
        return None


def _try_valhalla_egress(from_wgs84, to_wgs84, max_difficulty=None):
    """Tente un routage Valhalla depuis un point (potentiellement hors-reseau)
    vers une destination. Valide snap + detour. Retourne le resultat ou None."""
    vr = _route_or_none(from_wgs84, to_wgs84, max_difficulty)
    if vr is None:
        return None
    if is_detour_excessive(vr, from_wgs84, to_wgs84):
        logger.debug("egress detour excessif: %.1fkm", vr["distance_km"])
        return None
    if not _snap_ok(vr):
        logger.debug("egress snap trop loin: %.0f/%.0fm",
                     vr.get("snap_start_m", 0), vr.get("snap_end_m", 0))
        return None
    return vr


def _trail_egress(from_wgs84, end):
    """Graphe local OSM (trail_graph) de from vers end, au format d'une route Valhalla. None si echec."""
    try:
        bboxes = reduce_bbox(from_wgs84, end, margin_m=max(1000, HYBRID_BBOX_MARGIN_M // 2))
        tr = route_via_trail_graph(get_trail_gdf(bboxes["bbox_l93"]), from_wgs84, end)
    except Exception as e:
        logger.warning("trail_graph echec: %s", e)
        return None
    if tr is None:
        return None
    return {k: tr[k] for k in ("coords", "distance_km", "duration_s", "snap_start_m", "snap_end_m")}


# --- profil : donnees de controle des troncons (via ferrata, glaciers) ---

def _profile_checker(profile):
    """checks(coords) -> (vf_ids, glaciers) ; None = controle impossible. Memo par emprise."""
    fetched = []           # [(emprise, glaciers)] deja charges pendant ce calcul
    allow_climb = bool(getattr(profile, "climbing", False))
    allow_glacier = bool(getattr(profile, "glacier", False))

    def _inside(k, big):
        return big[0] <= k[0] and big[1] <= k[1] and big[2] >= k[2] and big[3] >= k[3]

    def _glaciers(key):
        if allow_glacier:
            return None
        try:
            x1, y1 = wgs84_to_l93(key[1], key[0])
            x2, y2 = wgs84_to_l93(key[3], key[2])
            return load_glaciers({"xmin": min(x1, x2), "ymin": min(y1, y2),
                                     "xmax": max(x1, x2), "ymax": max(y1, y2)})
        except Exception as e:
            logger.warning("controle glacier impossible: %s", e)
            return None

    def checks(coords):
        lats = [c[0] for c in coords]
        lons = [c[1] for c in coords]
        key = (min(lats), min(lons), max(lats), max(lons))
        vf = set()
        if not allow_climb:
            try:
                vf = via_ferrata_way_ids()
            except Exception as e:
                logger.warning("controle via ferrata impossible: %s", e)
                vf = None
        for big, gl in fetched:
            if _inside(key, big):
                return vf, gl
        # marge ~2 km pr que les tours suivants retombent dans la meme emprise
        key = (round(key[0] - 0.02, 3), round(key[1] - 0.03, 3),
               round(key[2] + 0.02, 3), round(key[3] + 0.03, 3))
        gl = _glaciers(key) if not allow_glacier else []
        fetched.append((key, gl))
        return vf, gl

    return checks


def _network_done(ctx, feature, strategy, layers_used, **extra):
    """Resultat final sans raster (reseau, GPX + reseau)."""
    ctx.progress("result", 0)
    return {
        "status": "ok",
        "route": feature,
        "computation_time_s": 0,
        "strategy": strategy,
        "valhalla_available": True,
        "layers_used": layers_used,
        "coverage": "full",
        **extra,
    }


def _reject_reason(vr, start, end):
    """Route Valhalla inutilisable ? -> raison ou None."""
    direct_km = haversine_km(start[0], start[1], end[0], end[1])
    if vr["distance_km"] < 0.01 and direct_km > GHOST_ROUTE_MIN_DISTANCE_KM:
        logger.warning("ghost route rejetee: %.3f km pour %.1f km vol d'oiseau",
                       vr["distance_km"], direct_km)
        return "ghost"
    if vr["snap_end_m"] > SNAP_MAX_DISTANCE_M or vr["snap_start_m"] > SNAP_MAX_DISTANCE_M:
        logger.warning("snap trop loin: start=%.0fm end=%.0fm > %.0fm",
                       vr["snap_start_m"], vr["snap_end_m"], SNAP_MAX_DISTANCE_M)
        return "snap_far"
    coords = vr["coords"]
    if len(coords) >= 2:
        c0, cN = coords[0], coords[-1]
        if haversine_km(c0[0], c0[1], cN[0], cN[1]) * 1000 < 10:
            logger.warning("ghost route: boucle (first~=last)")
            return "ghost"
    if len(coords) < 3:
        logger.warning("ghost route: %d points seulement", len(coords))
        return "ghost"
    return None


def _network_up(ctx):
    if not valhalla_available():   # ne leve jamais
        ctx.fallback("network", "raster", "valhalla_down")
        return False
    start_ok = _in_coverage(*ctx.start)
    end_ok = _in_coverage(*ctx.end)
    if not start_ok or not end_ok:
        logger.warning("hors couverture PBF: start_ok=%s end_ok=%s", start_ok, end_ok)
        ctx.warnings.append({"code": "valhalla_out_of_coverage",
                             "message": "Départ ou arrivée hors de la carte des sentiers : calcul hors sentier."})
        ctx.fallback("network", "raster", "out_of_coverage")
        return False
    return True


def _hybrid_leg(ctx):
    h = find_network_exit(ctx.start, ctx.end, max_difficulty=ctx.max_diff)
    if h is not None and not _in_forbidden(ctx, h["exit_point"]):
        leg = _walked_route(ctx, ctx.start, h["exit_point"], lambda: h["approach"])
        if leg is not None:
            return HybridLeg("exit", h["exit_point"], leg)
    h = find_network_entry(ctx.start, ctx.end, max_difficulty=ctx.max_diff)
    if h is not None and not _in_forbidden(ctx, h["entry_point"]):
        leg = _walked_route(ctx, h["entry_point"], ctx.end, lambda: h["continuation"])
        if leg is not None:
            return HybridLeg("entry", h["entry_point"], leg)
    return None


# --- jonctions : du point demande au reseau, a pied ---

def _access_window(point):
    """Emprise autour d'un point, None si le relief n'est pas sur place."""
    bboxes = clamp_bbox(window_around(point, point, JUNCTION_RADIUS_M), point, point, JUNCTION_RESOLUTION_M)
    return bboxes if has_terrain(bboxes["bbox_l93"]) else None


def _access_reach(ctx, point, backward=False):
    """Ce qu'on atteint a pied autour d'un point, None sans relief sur place."""
    bboxes = _access_window(point)
    if bboxes is None:
        return None
    return reach(point, raster_pass(ctx, bboxes, JUNCTION_RESOLUTION_M, point, point), backward)


def _off_trail_m(path, p):
    """Longueur hors sentier d'un chemin de la grille."""
    if p.terrain.on_trail is None:
        off = np.ones(len(path) - 1, bool)
    else:
        off = ~p.terrain.on_trail[tuple(cells(path)[1:].T)]
    return float(np.hypot(*np.diff(path, axis=0).T)[off].sum()) * p.resolution


def _access_leg(p, path, start, end):
    """Raccord a pied, au format d'une route Valhalla, de start a end exactement."""
    t = p.terrain
    feature, _ = _build_route_feature(path, t.dem, t.transform, t.glacier_mask, p.resolution,
                                      origins=_path_origins(path, t))
    props = feature["properties"]
    cells = feature["geometry"]["coordinates"]
    inner = cells if len(path) > 2 else []      # points voisins : tout droit
    return {
        "coords": [start] + [(la, lo) for lo, la, _ in inner] + [end],
        "elevations": [cells[0][2]] + [c[2] for c in inner] + [cells[-1][2]],
        "distance_km": max(props["distance_km"], round(haversine_km(*start, *end), 3)),
        "duration_s": props["time_tobler_h"] * 3600,
        "glacier_km": props["distance_km"] * props["glacier_pct"] / 100,
        "passages": steep_passages(path, t.slope, t.dem, STEEP_DEG, p.resolution, t.on_trail),
        "off_m": _off_trail_m(path, p),
        "origins": props["origins"][:1] + (props["origins"] if inner else []) + props["origins"][-1:],
        "beyond_m": 0,
    }


def _slope_beyond_m(ctx, path, p):
    """Metres hors sentier plus raides que le profil."""
    found = steep_passages(path, p.terrain.slope, p.terrain.dem, slope_limits(ctx.profile)[0], p.resolution, p.terrain.on_trail)
    return sum(x["length_m"] for x in found if not x["on_trail"])


def _fine_leg(ctx, r, hook):
    """Raccord entre le point et une accroche, refait a maille fine s'il est assez long pour que ca compte."""
    path = r.path(hook)
    ends = (hook, r.point) if r.backward else (r.point, hook)
    grid = r.grid
    if len(path) * grid.resolution > JUNCTION_TRACED_M:
        try:
            fine = _refine(ctx, grid, [(path, 0, 0)], *ends)
        except RouteNotFoundError:
            fine = None     # passage ferme vu de pres : on garde le trace a 5 m
        if fine is not None:
            grid, path = fine[0], fine[1][0][0]
    leg = _access_leg(grid, path, *ends)
    if ctx.free:
        leg["beyond_m"] = _slope_beyond_m(ctx, path, grid)
    return leg


def _flag_access(ctx, prof, legs):
    """Raccords qui sortent du profil : quelques metres raides se signalent, au-dela tout l'itineraire est hors profil."""
    slope_m = sum(x["beyond_m"] for x in legs)
    glacier_m = sum(max(1000 * x["glacier_km"] - ENDPOINT_CLEAR_M, 0) for x in legs)
    if getattr(ctx.profile, "glacier", False) or glacier_m <= GLACIER_TOUCH_M:
        glacier_m = 0
    viol = [{"reason": k, "km": m / 1000} for k, m in (("slope", slope_m), ("glacier", glacier_m)) if m]
    if not viol:
        return prof
    if prof["route"] is not None and (glacier_m or slope_m > JUNCTION_STEEP_MAX_M):
        prof = {**prof, "route": None, "free": prof["route"], "free_viol": []}
    if prof["route"] is not None:
        ctx.warnings.append({"code": "access_beyond_profile", "reasons": ["slope"],
                             "message": f"Raccord au sentier plus raide que votre profil sur {slope_m:.0f} m."})
    elif prof["free"] is not None:
        prof = {**prof, "free_viol": prof["free_viol"] + viol}
    return prof


def _junction_plan(ctx, route_between):
    """Meilleur trajet a pied + reseau + a pied. route_between(a, b) -> resultat de route_with_profile.
    -> le meme resultat, routes prolongees jusqu'aux points demandes ; None si pas de relief ou pas d'accroche."""
    # rien d'accessible dans le profil (point pose dans une pente) : raccord libre, et signale
    return _junctions(ctx, route_between) or _junctions(ctx, route_between, free=True)


def _hooked(prof):
    """Ecarte une route qui n'aboutit pas aux accroches demandees : un troncon exclu fait accrocher Valhalla
    plusieurs centaines de metres plus loin, et le trou serait comble tout droit."""
    def lands(vr):
        return vr is None or max(vr.get("snap_start_m", 0), vr.get("snap_end_m", 0)) <= JUNCTION_GAP_M
    out = {**prof, **{k: prof[k] if lands(prof[k]) else None for k in ("route", "free")}}
    return out if out["free"] is not None else {**out, "free_viol": []}


def _junctions(ctx, route_between, free=False):
    # opened : un refuge a 60 m du sentier garde son raccord, le controle final compte les metres
    sub = replace(ctx, progress=ProgressReporter(), free=free, opened=True, beyond_factor=JUNCTION_STEEP_FACTOR if free else 1.0)
    try:
        a = _access_reach(sub, ctx.start)
        b = a and _access_reach(sub, ctx.end, backward=True)
    except Exception as e:
        logger.warning("jonctions impossibles: %s", e)
        ctx.degrade("junctions")
        return None
    if not b:
        return None

    def rough(r, hook):
        return _access_leg(r.grid, r.path(hook), *((hook, r.point) if r.backward else (r.point, hook)))

    found = []      # (heures, prof, accroche depart, accroche arrivee)
    top = ctx.max_diff or MAX_GRADE
    for grade in dict.fromkeys((top, MAX_GRADE)):
        for p, q in best_pairs(a, b, grade):
            prof = _hooked(route_between(p, q))
            # hors profil : seulement si aucune paire ne donne de route dans le profil
            vr = prof["route"] or (prof["free"] if grade == MAX_GRADE else None)
            if vr is not None and len(vr["coords"]) > 1:
                found.append((_line(with_access(vr, rough(a, p), rough(b, q))), prof, p, q))
        if found:
            break
    direct = rough(a, ctx.end) if a.cell(ctx.end) is not None else None
    lines = [f[0] for f in found] + ([_line(direct)] if direct else [])
    if not lines:
        return None
    hours = moving_hours(lines)
    i = int(np.argmin(hours))
    if i == len(found):
        # les deux points sont voisins, passer par le reseau rallonge
        leg = _fine_leg(sub, a, ctx.end)
        prof = {"route": with_access(None, head=leg), "free": None, "free_viol": [], "unchecked": []}
        return _flag_access(ctx, prof, [leg])
    _, prof, p, q = found[i]
    head, tail = _fine_leg(sub, a, p), _fine_leg(sub, b, q)
    logger.info("jonctions: %.0f m au depart, %.0f m a l'arrivee, %.2f h", 1000 * head["distance_km"],
                1000 * tail["distance_km"], hours[i])
    prof = {**prof, **{k: with_access(prof[k], head, tail) for k in ("route", "free") if prof[k] is not None}}
    return _flag_access(ctx, prof, [head, tail])


def _warn_untraced(ctx, vr):
    gaps = [(name, vr.get(key, 0)) for name, key in (("départ", "snap_start_m"), ("arrivée", "snap_end_m"))]
    far = [f"{name} à {m:.0f} m du sentier" for name, m in gaps if m > JUNCTION_TRACED_M]
    if far:
        ctx.warnings.append({"code": "access_not_traced",
                             "message": ", ".join(far).capitalize() + " : cette partie n'est pas tracée."})


def _too_far_round(ctx, vr):
    """Le hors sentier merite-t-il d'etre calcule aussi ? -> raison ou None"""
    if is_detour_excessive(vr, ctx.start, ctx.end, DETOUR_CHECK_RATIO if "access_m" in vr else VALHALLA_DETOUR_THRESHOLD):
        return "detour"
    return "long_access" if vr.get("access_m", 0) > SNAP_MAX_DISTANCE_M else None


def _router(ctx):
    checks = _profile_checker(ctx.profile)
    rings = exclude_rings(_user_zones(ctx), ctx.start, ctx.end)

    def route(s, e, max_difficulty, exclude_locations=None):
        # l'itineraire libre ignore les zones, il sert d'alternative signalee
        more = {"exclude_polygons": rings} if rings and exclude_locations is not None else {}
        return valhalla_route(s, e, max_difficulty=max_difficulty, exclude_locations=exclude_locations, **more)
    return lambda a, b: route_with_profile(a, b, ctx.profile, route, checks, check.around([ctx.start, ctx.end]),
                                           _forbidden(ctx))


def _walked_route(ctx, a, b, without_relief):
    """Route de a a b dans le profil, raccords traces ; None si detour ou long raccord.
    Sans relief sur place, without_relief() decide avec Valhalla seul."""
    if _access_window(a) is None or _access_window(b) is None:
        return without_relief()
    leg = replace(ctx, start=a, end=b, warnings=[])
    try:
        prof = _junction_plan(leg, _router(ctx))
    except ValhallaError:
        return None
    vr = prof and prof["route"]
    if not vr or _too_far_round(leg, vr):
        return None
    return {**vr, "warnings": leg.warnings}


def _warn_unchecked(ctx, reasons, km=None):
    where = f" (sur {_fr(km)} km)" if km else ""
    ctx.warnings.append({
        "code": "profile_check_incomplete",
        "message": "Contrôle du profil incomplet : " + _reasons_text(reasons) + where + ".",
        "reasons": reasons,
    })


def _valhalla_plan(ctx, plan):
    """Route Valhalla dans le profil, controles fantome et snap, choix de la strategie."""
    route_between = _router(ctx)
    prof = _junction_plan(ctx, route_between)
    joined = prof is not None
    if not joined:
        prof = route_between(ctx.start, ctx.end)
    vr = prof["route"]
    if prof["free"] is not None:
        plan.oop = prof
    if prof["unchecked"]:
        _warn_unchecked(ctx, prof["unchecked"], vr and vr.get("edges") and unchecked_km(vr["edges"]))

    reason = "no_route"
    if vr is not None:
        logger.info("valhalla: dist=%.2fkm snap_start=%.0fm snap_end=%.0fm",
                    vr["distance_km"], vr["snap_start_m"], vr["snap_end_m"])
        reason = None if joined else _reject_reason(vr, ctx.start, ctx.end)
        if reason is not None:
            vr = None

    if vr is not None:
        # detour -> raster, mais on garde vr pour tenter des ponts
        plan.valhalla_result = vr
        plan.network = vr if joined else None
        plan.strategy = "network"
        why = _too_far_round(ctx, vr)
        if why:
            plan.strategy = "raster"
            ctx.fallback("network", "raster", why)
    elif joined and _too_far_round(ctx, plan.oop["free"]):
        # hors profil et en plus un grand tour ou un long raccord : le hors sentier fera mieux
        plan.strategy = "raster"
        ctx.fallback("network", "raster", "no_route_in_profile")
    elif (plan.oop is not None and prof["route"] is None
          and _snap_ok(plan.oop["free"])):
        # rien sur sentiers dans le profil : pas d'itineraire principal,
        # pas de bascule raster, l'itineraire hors profil en alternative signalee
        plan.strategy = "out_of_profile"
        ctx.fallback("network", "out_of_profile", "no_route_in_profile")
    else:
        # NoRoute / ghost / snap loin -> tenter hybride
        plan.hybrid = _hybrid_leg(ctx)
        plan.strategy = "hybrid" if plan.hybrid is not None else "raster"
        ctx.fallback("network", plan.strategy, reason)


def _out_of_profile_done(ctx, plan):
    alt = _out_of_profile_feature(plan.oop["free"], plan.oop["free_viol"], route_index=0)
    reasons = [r["reason"] for r in alt["properties"]["out_of_profile"]]
    ctx.warnings.append({
        "code": "no_route_in_profile",
        "message": "Aucun itinéraire sur sentiers dans votre profil. Itinéraire hors profil : "
                   + _reasons_text(reasons) + ".",
        "reasons": reasons,
    })
    logger.info("hors profil: %s", alt["properties"]["out_of_profile"])
    return {
        "status": "out_of_profile",
        "route": None,
        "routes": [alt],
        "n_routes": 1,
        "computation_time_s": 0,
        "strategy": "network",
        "valhalla_available": True,
        "layers_used": ["valhalla"],
        "coverage": "full",
    }


def _network_route_done(ctx, plan):
    vr = plan.valhalla_result
    feature = valhalla_to_geojson_feature(vr)
    _warn_untraced(ctx, vr)
    extra = {"snap_start_m": round(vr.get("snap_start_m", 0), 1),
             "snap_end_m": round(vr.get("snap_end_m", 0), 1)}
    if plan.oop is not None:
        alt = _out_of_profile_feature(plan.oop["free"], plan.oop["free_viol"], route_index=1)
        reasons = [r["reason"] for r in alt["properties"]["out_of_profile"]]
        extra.update(routes=[feature, alt], n_routes=2)
        ctx.warnings.append({
            "code": "out_of_profile_alternative",
            "message": "Alternative hors profil : " + _reasons_text(reasons) + ".",
            "reasons": reasons,
        })
    return _network_done(ctx, feature, "network", ["valhalla"], **extra)


def _gpx_attempt(ctx):
    ctx.progress("gpx_graph", 0)
    gpx_result = None
    try:
        gpx_result = route_via_gpx(ctx.start, ctx.end)
        if gpx_result is not None:
            logger.info("gpx graph: coverage=%s, %.2fkm via %s",
                        gpx_result["coverage"], gpx_result["distance_km"],
                        gpx_result["gpx_sources"])
    except Exception as e:
        logger.warning("gpx graph echec: %s", e)
        ctx.degrade("gpx_graph")
    ctx.progress("gpx_graph", 1.0)
    return gpx_result


def _gpx_done(ctx, approach, gpx_result, egress, trail=False):
    for leg in (approach, egress):
        ctx.warnings.extend((leg or {}).get("warnings") or [])
    feature = assemble_gpx_route(approach, gpx_result, egress)
    if gpx_result.get("reasons"):
        feature["properties"].update(is_optimal=False, out_of_profile=gpx_result["reasons"])
    if gpx_result.get("unchecked"):
        _warn_unchecked(ctx, gpx_result["unchecked"])
    if trail:
        feature["properties"]["strategy"] = "gpx_trail_hybrid"
        return _network_done(ctx, feature, "gpx_trail_hybrid",
                             ["gpx_graph", "valhalla", "trail_graph"])
    return _network_done(ctx, feature, "gpx_hybrid", ["gpx_graph", "valhalla"])


def _checked_leg(vr, a, b, label, check_start=False, check_end=False):
    """Route Valhalla d'un troncon GPX : None si detour ou snap trop loin."""
    if vr is None:
        return None
    if is_detour_excessive(vr, a, b):
        logger.warning("gpx %s: detour excessif (%.1fkm), drop", label, vr["distance_km"])
        return None
    if not _snap_ok(vr, start=check_start, end=check_end):
        logger.warning("gpx %s: snap trop loin (%.0f/%.0fm), drop", label,
                       vr.get("snap_start_m", 0), vr.get("snap_end_m", 0))
        return None
    return vr


def _gpx_approach(ctx, portal, label):
    """Du depart jusqu'a la trace."""
    osm = portal["osm_coords"]
    return _walked_route(ctx, ctx.start, portal["gpx_coords"], lambda: _checked_leg(
        _route_or_none(ctx.start, osm, ctx.max_diff), ctx.start, osm, label, check_start=True))


def _gpx_egress(ctx, portal):
    """De la trace jusqu'a l'arrivee."""
    osm = portal["osm_coords"]
    return _walked_route(ctx, portal["gpx_coords"], ctx.end, lambda: _checked_leg(
        _route_or_none(osm, ctx.end, ctx.max_diff), osm, ctx.end, "egress", check_end=True))


def _gpx_full(ctx, plan):
    """GPX de bout en bout : approche Valhalla + GPX + sortie Valhalla (ou trail_graph).
    Peut degrader le resultat GPX en partiel (le raster prendra le relais)."""
    gpx = plan.gpx_result
    entry_p, exit_p = gpx["entry_portal"], gpx["exit_portal"]
    approach = _gpx_approach(ctx, entry_p, "full approach")
    egress = _gpx_egress(ctx, exit_p)
    # avec le relief sur place on trace tout : un trou ne se saute plus
    relief = _access_window(ctx.start) is not None and _access_window(ctx.end) is not None
    max_gap = JUNCTION_TRACED_M if relief else SNAP_MAX_DISTANCE_M

    # sans approche viable, le GPX doit partir assez pres du depart
    if approach is None:
        c = entry_p["gpx_coords"]
        d_m = haversine_km(c[0], c[1], ctx.start[0], ctx.start[1]) * 1000
        if d_m > max_gap:
            logger.warning("gpx full -> partial: entry a %.0fm du depart sans approach", d_m)
            ctx.fallback("gpx_full", "gpx_partial", "gpx_entry_far")
            plan.gpx_result = {**gpx, "coverage": "partial", "gpx_exit_wgs84": exit_p["gpx_coords"]}
            return None

    trail = False
    if egress is None:
        c = exit_p["gpx_coords"]
        d_m = haversine_km(c[0], c[1], ctx.end[0], ctx.end[1]) * 1000
        if d_m > min(50, max_gap):
            egress = None if relief else _trail_egress(c, ctx.end)
            if egress is not None:
                logger.info("gpx full: trail_graph egress OK (%.2fkm)", egress["distance_km"])
            elif d_m > max_gap:
                logger.warning("gpx full -> partial: exit a %.0fm de dest, trail_graph echec", d_m)
                ctx.fallback("gpx_full", "gpx_partial", "gpx_exit_far")
                plan.gpx_result = {**gpx, "coverage": "partial", "gpx_exit_wgs84": c}
                return None

    if approach is None and egress is None:
        return None
    # le trail_graph ici reste etiquete gpx_hybrid (comme avant)
    return _gpx_done(ctx, approach, plan.gpx_result, egress, trail=trail)


def _gpx_partial_forward(ctx, plan):
    """Portail cote depart, le GPX s'etend vers la destination."""
    gpx = plan.gpx_result
    entry_p, gpx_exit = gpx["entry_portal"], gpx.get("gpx_exit_wgs84")
    if not (entry_p and gpx_exit):
        return None
    approach = _gpx_approach(ctx, entry_p, "fwd approach")
    if approach is None:
        return None

    # le reseau OSM reprend peut-etre de l'autre cote du gap
    egress = _walked_route(ctx, gpx_exit, ctx.end,
                           lambda: _try_valhalla_egress(gpx_exit, ctx.end, max_difficulty=ctx.max_diff))
    if egress is not None:
        logger.info("gpx fwd->full: egress OK (%.2fkm)", egress["distance_km"])
        return _gpx_done(ctx, approach, gpx, egress)

    logger.info("gpx fwd: pas d'egress Valhalla, tentative trail_graph")
    egress = _trail_egress(gpx_exit, ctx.end) if _access_window(gpx_exit) is None else None
    if egress is not None:
        logger.info("gpx fwd->full via trail_graph: %.2fkm", egress["distance_km"])
        return _gpx_done(ctx, approach, gpx, egress, trail=True)

    # ni Valhalla ni trail_graph : raster depuis la sortie du GPX
    plan.strategy = "hybrid"
    ctx.fallback("gpx_partial", "hybrid", "no_egress")
    plan.hybrid = HybridLeg("gpx_forward", gpx_exit, approach, gpx)
    plan.valhalla_result = approach
    logger.info("gpx fwd: aucun egress, raster depuis (%.5f,%.5f) -> dest", gpx_exit[0], gpx_exit[1])
    return None


def _gpx_partial_reverse(ctx, plan):
    """Portail cote destination, le GPX s'etend vers le depart."""
    gpx = plan.gpx_result
    exit_p, gpx_entry = gpx["exit_portal"], gpx.get("gpx_entry_wgs84")
    if not (exit_p and gpx_entry):
        return None
    egress = _walked_route(ctx, exit_p["gpx_coords"], ctx.end, lambda: _try_valhalla_egress(
        exit_p["osm_coords"], ctx.end, max_difficulty=ctx.max_diff))
    if egress is None:
        return None

    approach = _walked_route(ctx, ctx.start, gpx_entry, lambda: _checked_leg(
        _route_or_none(ctx.start, gpx_entry, ctx.max_diff), ctx.start, gpx_entry, "rev approach", check_start=True))
    if approach is not None:
        logger.info("gpx rev->full: approach %.2fkm + egress %.2fkm",
                    approach["distance_km"], egress["distance_km"])
        return _gpx_done(ctx, approach, gpx, egress)

    # approche impossible : raster start -> GPX + egress
    plan.strategy = "hybrid"
    ctx.fallback("gpx_partial", "hybrid", "no_approach")
    plan.hybrid = HybridLeg("gpx_reverse", gpx_entry, egress, gpx)
    logger.info("gpx rev: raster start->(%.5f,%.5f) + GPX + egress", gpx_entry[0], gpx_entry[1])
    return None


def _gpx_or_network(ctx, plan, done):
    """La trace GPX n'est prise que si elle va plus vite que le reseau seul."""
    h = plan.hybrid
    if plan.network is None or (done is None and h is None):
        return done
    if done is not None:
        line = done["route"]["geometry"]["coordinates"]
    else:   # reste un bout de hors sentier a calculer : deja plus long sans lui, inutile d'aller plus loin
        parts = (h.valhalla, None) if h.kind == "gpx_forward" else (None, h.valhalla)
        line = assemble_gpx_route(parts[0], h.gpx, parts[1])["geometry"]["coordinates"]
    gpx_h, net_h = moving_hours([line, _line(plan.network)])
    logger.info("gpx: %.2f h, reseau seul %.2f h", gpx_h, net_h)
    if gpx_h < net_h:
        return done
    _drop_gpx(ctx, plan)
    return None


def _drop_gpx(ctx, plan):
    """Retour au reseau seul, a comparer au hors sentier."""
    ctx.fallback("gpx_hybrid", "raster", "network_faster")
    plan.strategy, plan.hybrid, plan.gpx_result = "raster", None, None
    plan.valhalla_result = plan.network


def _gpx_plan(ctx, plan):
    plan.gpx_result = _gpx_attempt(ctx)
    gpx = plan.gpx_result
    if gpx is None or not plan.valhalla_up:
        return None
    gpx.update(check.trace_check(gpx, ctx.profile, ctx.max_diff, check.around([ctx.start, ctx.end]),
                                 _forbidden(ctx)))
    if gpx["coverage"] == "full":
        done = _gpx_full(ctx, plan)
        if done is not None:
            return done
    if plan.gpx_result["coverage"] == "partial":
        if plan.gpx_result.get("direction", "forward") == "forward":
            return _gpx_partial_forward(ctx, plan)
        if plan.gpx_result.get("direction") == "reverse":
            return _gpx_partial_reverse(ctx, plan)
    return None


def _gpx_choice(ctx, plan):
    """Trace GPX retenue, ou mise de cote si elle sort du profil. -> resultat final ou None"""
    before, n = replace(plan), len(ctx.warnings)
    done = _gpx_plan(ctx, plan)
    if plan.gpx_result is None or not plan.gpx_result.get("reasons"):
        done = _gpx_or_network(ctx, plan, done)
        if done is None:
            del ctx.warnings[n:]    # avertissements d'un trace abandonne
        return done
    logger.info("gpx hors profil: %s", plan.gpx_result["reasons"])
    ctx.fallback("gpx_hybrid", before.strategy, "gpx_out_of_profile")
    del ctx.warnings[n:]
    for k in ("strategy", "hybrid", "valhalla_result", "gpx_result"):
        setattr(plan, k, getattr(before, k))
    plan.refused = done and done["route"]
    return None


def plan_network(ctx):
    """Etage 1 : reseau d'abord. -> NetworkPlan (done rempli si le reseau suffit)."""
    plan = NetworkPlan()
    ctx.progress("network", 0)
    plan.valhalla_up = _network_up(ctx)
    if plan.valhalla_up:
        try:
            _valhalla_plan(ctx, plan)
        except ValhallaError:
            plan.strategy = "raster"
            ctx.fallback("network", "raster", "valhalla_error")
    ctx.progress("network", 1.0)

    if plan.strategy == "out_of_profile":
        plan.done = _out_of_profile_done(ctx, plan)
        return plan
    h = plan.hybrid
    logger.info("strategy=%s valhalla_up=%s hybrid_info=%s", plan.strategy, plan.valhalla_up,
                h.kind if h else None)

    if plan.strategy != "network":
        plan.done = _gpx_choice(ctx, plan)
        if plan.done is not None:
            return plan
    if plan.strategy == "network":
        plan.done = _network_route_done(ctx, plan)
    return plan
