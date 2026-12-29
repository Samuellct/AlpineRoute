# etage 5 : assemblage des traces et de la reponse

import logging

import numpy as np

from alpineroute.config import STEEP_DEG
from alpineroute.cost.steep import slope_limits, steep_passages
from alpineroute.routing import check
from alpineroute.routing.hybrid import assemble_gpx_route, assemble_route, shift_passage
from alpineroute.routing.profile import MAX_GRADE
from alpineroute.routing.pathfinding import cells
from alpineroute.stages.context import _reasons_text
from alpineroute.stages.features import _build_route_feature, _path_origins

logger = logging.getLogger(__name__)


def _join(head, tail, assembled):
    """Concatene deux features (raster et GPX) dans assembled, stats sommees."""
    raster = tail if assembled is head else head
    merged = head["geometry"]["coordinates"] + tail["geometry"]["coordinates"]
    assembled["geometry"]["coordinates"] = merged
    a, r = assembled["properties"], raster["properties"]
    head = {"properties": dict(head["properties"]), "geometry": head["geometry"]}   # avant les sommes
    a["distance_km"] = round(a["distance_km"] + r.get("distance_km", 0), 2)
    a["dplus_m"] = round(a["dplus_m"] + r.get("dplus_m", 0))
    a["dminus_m"] = round(a["dminus_m"] + r.get("dminus_m", 0))
    a["time_tobler_h"] = round(a["time_tobler_h"] + r.get("time_tobler_h", 0), 1)
    head_km = head["properties"]["distance_km"]
    a["steep_passages"] = (head["properties"].get("steep_passages") or []) + [
        shift_passage(x, head_km) for x in tail["properties"].get("steep_passages") or []]
    if assembled is tail:
        a["sac_scale_segments"] = [{**x, "from_km": round(x["from_km"] + head_km, 3), "to_km": round(x["to_km"] + head_km, 3)}
                                   for x in a["sac_scale_segments"]]
    a["n_points"] = len(merged)
    a["origins"] = head["properties"]["origins"] + tail["properties"]["origins"]
    a["strategy"] = "gpx_hybrid"
    return assembled


def _assemble_hybrid(h, raster_feature):
    if h.kind == "gpx_forward":
        # Valhalla approche + GPX milieu + raster fin
        gpx_part = assemble_gpx_route(h.valhalla, h.gpx, None)
        logger.info("gpx partial assembled: Valhalla + GPX + raster")
        return _join(gpx_part, raster_feature, gpx_part)
    if h.kind == "gpx_reverse":
        # raster debut + GPX + Valhalla sortie
        gpx_part = assemble_gpx_route(None, h.gpx, h.valhalla)
        logger.info("gpx reverse assembled: raster + GPX + Valhalla egress")
        return _join(raster_feature, gpx_part, gpx_part)
    order = "valhalla_first" if h.kind == "exit" else "raster_first"
    return assemble_route(h.valhalla["coords"], raster_feature, h.point,
                          valhalla_stats=h.valhalla, order=order)


def _layers_used(plan, terrain):
    layers = ["dem", "terrain"]
    if terrain.trail_cost is not None:
        layers.append("osm_trails")
    if terrain.barrier_masks is not None:
        layers.append("osm_barriers")
    if terrain.segments_loaded:
        layers.append("segments")
    if terrain.glacier_mask is not None:
        layers.append("glacier")
    if plan.strategy == "hybrid":
        layers.append("valhalla")
    if plan.gpx_result is not None:
        layers.append("gpx_graph")
    return layers


def _describe_raster(ctx, feature, path, terrain):
    """Passages raides du trace et, hors profil, longueurs par motif."""
    props, res = feature["properties"], ctx.resolution
    props["steep_passages"] = steep_passages(path, terrain.slope, terrain.dem, STEEP_DEG, res, terrain.on_trail)
    if not ctx.free:
        return
    beyond = [x for x in steep_passages(path, terrain.slope, terrain.dem, slope_limits(ctx.profile)[0], res, terrain.on_trail)
              if not x["on_trail"]]
    found = {"slope": sum(x["length_m"] for x in beyond) / 1000}
    if terrain.glacier_mask is not None and not getattr(ctx.profile, "glacier", False):
        found["glacier"] = props["distance_km"] * props["glacier_pct"] / 100
    if ctx.max_diff is not None and ctx.max_diff < MAX_GRADE:
        found["grade"] = check.hard_trail_km(feature, ctx.max_diff)
    if terrain.ferrata is not None:
        on = terrain.ferrata[tuple(cells(path)[1:].T)]
        found["via_ferrata"] = float(np.hypot(*np.diff(path, axis=0).T)[on].sum()) * res / 1000
    props["out_of_profile"] = [{"reason": k, "km": round(v, 2)} for k, v in sorted(found.items()) if v >= 0.005]


def assemble(ctx, plan, terrain, paths):
    """Etage 5 : features, raccord hybride, stats, avertissements. -> resultat"""
    ctx.progress("result", 0)
    routes = []
    total_dt = 0
    for i, (path_coords, path_cost, dt) in enumerate(paths):
        if len(path_coords) == 0:
            continue
        feature, _ = _build_route_feature(path_coords, terrain.dem, terrain.transform,
                                          terrain.glacier_mask, terrain.dem_res,
                                          route_index=i, path_cost=path_cost,
                                          origins=_path_origins(path_coords, terrain))
        routes.append(feature)
        total_dt += dt

        _describe_raster(ctx, feature, path_coords, terrain)

    if plan.strategy == "hybrid" and plan.hybrid is not None and routes:
        raster = routes[0]["properties"]
        routes[0] = _assemble_hybrid(plan.hybrid, routes[0])
        props = routes[0]["properties"]
        if plan.hybrid.gpx is None:
            # km depuis le depart de l'itineraire complet
            shift = props["distance_km"] - raster["distance_km"] if plan.hybrid.raster_starts_here else 0
            net = plan.hybrid.valhalla.get("passages") or []
            props["steep_passages"] = ([shift_passage(x, shift) for x in raster["steep_passages"]]
                                       + [shift_passage(x, 0 if shift else raster["distance_km"]) for x in net])
        if ctx.free:
            props["out_of_profile"] = raster["out_of_profile"]
    ctx.progress("result", 0.5)

    if not plan.valhalla_up:
        coverage = "none"
    elif plan.strategy in ("hybrid", "network"):
        coverage = "full"
    else:
        coverage = "partial"
    gpx = plan.gpx_result
    # GPX partiel utilise -> la strategie affichee est gpx_hybrid
    strategy = plan.strategy
    if (gpx is not None and gpx["coverage"] == "partial"
            and plan.hybrid is not None and plan.hybrid.kind == "gpx_forward"):
        strategy = "gpx_hybrid"

    result = {
        "status": "ok",
        "route": routes[0] if routes else None,
        "computation_time_s": round(total_dt, 1),
        "strategy": strategy,
        "valhalla_available": plan.valhalla_up,
        "layers_used": _layers_used(plan, terrain),
        "dem_source": terrain.dem_info["source"],
        "dem_resolution_m": terrain.dem_res,
        "coverage": coverage,
    }
    vr = plan.valhalla_result
    if vr is not None:
        result["snap_start_m"] = round(vr.get("snap_start_m", 0), 1)
        result["snap_end_m"] = round(vr.get("snap_end_m", 0), 1)
    if len(routes) > 1:
        result["routes"] = routes
        result["n_routes"] = len(routes)
    return result


def _with_refused(ctx, plan, result):
    """Ajoute la trace GPX hors profil aux alternatives."""
    if plan.refused is None:
        return result
    routes = result.get("routes") or [result["route"]]
    plan.refused["properties"]["route_index"] = len(routes)
    result.update(routes=[*routes, plan.refused], n_routes=len(routes) + 1)
    return result


def _only_refused(plan):
    """Rien d'autre que la trace GPX hors profil."""
    return {"status": "ok", "route": plan.refused, "computation_time_s": 0, "strategy": "gpx_hybrid",
            "valhalla_available": True, "layers_used": ["gpx_graph", "valhalla"], "coverage": "full"}


def _raster_out_of_profile(ctx, result):
    """Rien dans le profil : pas d'itineraire principal, les traces libres restent en alternatives signalees."""
    routes = result.pop("routes", None) or [result["route"]]
    for f in routes:
        f["properties"]["is_optimal"] = False
    reasons = [x["reason"] for x in routes[0]["properties"]["out_of_profile"]]
    ctx.warnings.append({
        "code": "no_route_in_profile",
        "message": "Aucun itinéraire hors sentier dans votre profil. Itinéraire hors profil : "
                   + _reasons_text(reasons) + ".",
        "reasons": reasons,
    })
    result.update(status="out_of_profile", route=None, routes=routes, n_routes=len(routes))
    return result
