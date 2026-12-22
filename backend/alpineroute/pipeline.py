# pipeline integre -- chaine bout-en-bout de la requete au GeoJSON
# remplace le chargement au startup

import json
import math
import logging
import numpy as np

from alpineroute.config import (
    MAX_GRID_PIXELS, MAX_GRID_PIXELS_ANISO,
    MAX_ROUTE_POINTS_API, NODATA_VALUE, DB_PATH,
    ISOTROPIC_WARNING_DPLUS_M, STREAM_CROSSING_PENALTY,
    SNAP_MAX_DISTANCE_M, GHOST_ROUTE_MIN_DISTANCE_KM, HYBRID_BBOX_MARGIN_M,
    VALHALLA_COVERAGE_BBOX,
)
from alpineroute.utils import (
    compute_bbox, load_dem, wgs84_to_pixel, pixel_to_l93,
    compute_path_stats, reproject_to_wgs84, wgs84_to_l93,
    PointOutOfBoundsError, DownloadError, GridTooLargeError, RouteNotFoundError,
)
from alpineroute.dem.download import get_dem, read_dem_source
from alpineroute.dem.terrain import compute_slope_aspect, compute_roughness
from alpineroute.cost.landcover import get_landcover_cost
from alpineroute.cost.glacier import get_glacier_mask
from alpineroute.cost.surface import (
    build_cost_surface, build_base_cost,
    compute_slope_cost, compute_altitude_cost,
    compute_hillslope_cost,
)
from alpineroute.cost.radiation import get_radiation_cost
from alpineroute.cost.trails import get_trail_cost
from alpineroute.cost.barriers import get_barrier_masks
from alpineroute.cost.zones import rasterize_user_zones
from alpineroute.cost.cache import cost_cache_key, get_cached_cost, save_cost_cache
from alpineroute.routing.pathfinding import (
    prepare_cost_grid, run_pathfinding, run_pathfinding_alternatives,
    dijkstra_anisotropic, run_aniso_alternatives,
)
from alpineroute.routing.network import (
    valhalla_available, valhalla_route, is_detour_excessive, haversine_km,
)
from alpineroute.routing.hybrid import (
    valhalla_to_geojson_feature, detect_detour_segments,
    compute_raster_bridge, apply_bridges,
    assemble_route, reduce_bbox,
    find_network_exit, find_network_entry,
    assemble_gpx_route,
)
from alpineroute.routing.gpx_graph import route_via_gpx, gpx_to_geojson_feature
from alpineroute.routing.trail_graph import route_via_trail_graph
from alpineroute.routing.profile import (
    route_with_profile, max_difficulty as profile_max_difficulty,
    via_ferrata_way_ids, glacier_polygons, summarize as summarize_violations,
)
from alpineroute.cost.trails import get_trail_gdf
from alpineroute.alpine.segments import (
    load_segments_for_bbox, rasterize_segments, merge_trail_layers,
)
from alpineroute.db.crud import list_zones, save_route
from alpineroute.utils import ValhallaError

logger = logging.getLogger(__name__)

# cache de la derniere surface de cout (pour le calque front)
_last_cost_surface: dict = {}
# cache du dernier DEM (pour le calque altitude front)
_last_dem_surface: dict = {}


# poids SSE par etape (total = 100%)
_STEP_WEIGHTS = {
    "network": 5,
    "gpx_graph": 2,
    "bbox": 0,
    "cache": 1,
    "dem": 30,
    "terrain": 12,
    "worldcover": 5,
    "glacier": 5,
    "radiation": 3,
    "osm": 5,
    "cost": 5,
    "zones": 2,
    "pathfinding": 19,
    "result": 6,
}


def _progress(callback, step, pct_within_step=1.0):
    """Envoie le progress SSE. pct_within_step = 0..1 dans l'etape courante."""
    if callback is None:
        return

    steps = list(_STEP_WEIGHTS.keys())
    idx = steps.index(step)
    base = sum(_STEP_WEIGHTS[s] for s in steps[:idx])
    current = base + _STEP_WEIGHTS[step] * pct_within_step
    callback(int(current), step)


def _in_coverage(lat, lon):
    """Check si un point WGS84 est dans la bbox du PBF Valhalla."""
    w, s, e, n = VALHALLA_COVERAGE_BBOX
    return s <= lat <= n and w <= lon <= e


def _try_valhalla_egress(from_wgs84, to_wgs84, max_difficulty=None):
    """Tente un routage Valhalla depuis un point (potentiellement hors-reseau)
    vers une destination. Valide snap + detour. Retourne le resultat ou None."""
    try:
        vr = valhalla_route(from_wgs84, to_wgs84, max_difficulty=max_difficulty)
    except Exception:
        return None
    if vr is None:
        return None
    if is_detour_excessive(vr["distance_km"], from_wgs84, to_wgs84):
        logger.debug("egress detour excessif: %.1fkm", vr["distance_km"])
        return None
    if vr.get("snap_end_m", 0) > SNAP_MAX_DISTANCE_M:
        logger.debug("egress snap end trop loin: %.0fm", vr["snap_end_m"])
        return None
    if vr.get("snap_start_m", 0) > SNAP_MAX_DISTANCE_M:
        logger.debug("egress snap start trop loin: %.0fm", vr["snap_start_m"])
        return None
    return vr


# --- profil : donnees de controle des troncons (via ferrata, glaciers) ---

def _profile_checker(profile):
    """checks(coords) -> (vf_ids, glaciers) ; None = controle impossible. Memo par emprise."""
    fetched = []           # [(emprise, glaciers)] deja charges pendant ce calcul
    allow_climb = bool(getattr(profile, "climbing", False))
    allow_glacier = bool(getattr(profile, "glacier", False))

    def _inside(k, big):
        return big[0] <= k[0] and big[1] <= k[1] and big[2] >= k[2] and big[3] >= k[3]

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
        gl = None if not allow_glacier else []
        if not allow_glacier:
            try:
                x1, y1 = wgs84_to_l93(key[1], key[0])
                x2, y2 = wgs84_to_l93(key[3], key[2])
                gl = glacier_polygons({"xmin": min(x1, x2), "ymin": min(y1, y2),
                                       "xmax": max(x1, x2), "ymax": max(y1, y2)})
            except Exception as e:
                logger.warning("controle glacier impossible: %s", e)
                gl = None
        fetched.append((key, gl))
        return vf, gl

    return checks


_PROFILE_REASON_TEXT = {
    "grade": "cotation au-dessus du profil",
    "via_ferrata": "via ferrata",
    "glacier": "glacier",
}


def _out_of_profile_feature(free, free_viol, route_index):
    f = valhalla_to_geojson_feature(free, route_index=route_index)
    props = f["properties"]
    props["is_optimal"] = False
    props["out_of_profile"] = summarize_violations(free_viol)
    # glacier_pct vaut 0 en dur en mode reseau : ici on connait les km sur glacier
    gl_km = sum(v["km"] for v in props["out_of_profile"] if v["reason"] == "glacier")
    if gl_km and props["distance_km"]:
        props["glacier_pct"] = round(min(100.0, gl_km / props["distance_km"] * 100), 1)
    return f


# couches optionnelles : panne = calcul sans elle + avertissement, et pas de cache
_LAYER_LABELS = {
    "landcover": "occupation du sol",
    "glacier": "glaciers",
    "radiation": "ensoleillement",
    "osm_trails": "sentiers OSM",
    "osm_barriers": "obstacles OSM",
    "segments": "segments enregistrés",
    "user_zones": "zones personnelles",
}


def _optional_layer(name, degraded, fn, *args, **kwargs):
    """Appelle fn ; si ca plante, note la couche dans degraded et renvoie None."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        logger.warning("couche %s indisponible (non bloquant): %s", name, e)
        degraded.append(name)
        return None


def _layers_warning(degraded):
    labels = ", ".join(_LAYER_LABELS.get(n, n) for n in degraded)
    return {
        "code": "layer_unavailable",
        "message": f"Calcul fait sans : {labels} (source indisponible).",
        "layers": list(degraded),
    }


def _wrap_dem_progress(callback):
    """Convertit le callback get_dem(step, i, n) en progress global."""
    if callback is None:
        return None

    def _dem_cb(step, current, total):
        if total > 0:
            pct = current / total
        else:
            pct = 0
        _progress(callback, "dem", pct)

    return _dem_cb


def _build_route_feature(path_coords, dem, transform, glacier_mask,
                         resolution, route_index=0, path_cost=0):
    """Construit un GeoJSON Feature + stats pour un trajet.
    Retourne (feature_dict, stats_dict)."""
    stats, arrays = compute_path_stats(
        path_coords, dem, transform, glacier_mask)

    # reprojection WGS84
    l93_coords = np.column_stack([arrays["x_l93"], arrays["y_l93"]])
    wgs84 = reproject_to_wgs84(l93_coords)

    lons, lats = wgs84[:, 0], wgs84[:, 1]
    elevations = arrays["elevations"]

    # sous-echantillonnage si trop de points
    n = len(lons)
    if n > MAX_ROUTE_POINTS_API:
        step = max(1, n // MAX_ROUTE_POINTS_API)
        idx = np.arange(0, n, step)
        if idx[-1] != n - 1:
            idx = np.append(idx, n - 1)
        lons, lats, elevations = lons[idx], lats[idx], elevations[idx]

    coordinates = [
        [round(float(lo), 6), round(float(la), 6),
         None if np.isnan(el) else round(float(el), 1)]
        for lo, la, el in zip(lons, lats, elevations)
    ]

    feature = {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coordinates},
        "properties": {
            "route_index": route_index,
            "is_optimal": route_index == 0,
            "distance_km": round(stats["dist_2d_m"] / 1000, 2),
            "dplus_m": round(stats["dplus"]),
            "dminus_m": round(stats["dminus"]),
            "time_tobler_h": round(stats["time_tobler_h"], 1),
            "glacier_pct": round(stats["glacier_pct"], 1),
            "cost_total": round(path_cost, 2),
            "n_points": len(coordinates),
            "resolution_m": resolution,
        },
    }

    return feature, stats


def _route_is_usable(route):
    if not route:
        return False
    coords = route.get("geometry", {}).get("coordinates") or []
    return len(coords) >= 2 and route.get("properties", {}).get("distance_km", 0) > 0


def run_pipeline(req, progress_callback=None):
    """Pipeline complet: coords -> GeoJSON result.
    req: RouteRequest (pydantic model)
    progress_callback(pct: int, step: str): pour SSE
    """
    result = _run_pipeline(req, progress_callback)
    # garde-fou : jamais de status ok avec une route vide
    if result.get("status") == "ok" and not _route_is_usable(result.get("route")):
        raise RouteNotFoundError("route vide ou nulle en sortie du pipeline")
    return result


def _run_pipeline(req, progress_callback=None):
    start = (req.start_lat, req.start_lon)
    end = (req.end_lat, req.end_lon)
    warnings = []
    degraded = []
    profile = getattr(req, "profile", None)
    max_diff = profile_max_difficulty(profile)
    oop = None  # itineraire libre qui sort du profil (alternative signalee)

    # -- 0. tentative reseau (Valhalla)
    _progress(progress_callback, "network", 0)
    strategy = "raster"
    valhalla_result = None
    hybrid_info = None
    valhalla_up = False

    try:
        valhalla_up = valhalla_available()
    except Exception:
        pass

    # verif couverture PBF avant d'appeler Valhalla
    if valhalla_up:
        start_ok = _in_coverage(start[0], start[1])
        end_ok = _in_coverage(end[0], end[1])
        if not start_ok or not end_ok:
            logger.warning("hors couverture PBF: start_ok=%s end_ok=%s", start_ok, end_ok)
            warnings.append({"code": "valhalla_out_of_coverage",
                             "message": "Point(s) hors couverture Valhalla, routage raster."})
            valhalla_up = False

    if valhalla_up:
        try:
            prof = route_with_profile(
                start, end, profile,
                lambda s, e, max_difficulty, exclude_locations=None: valhalla_route(
                    s, e, max_difficulty=max_difficulty, exclude_locations=exclude_locations),
                _profile_checker(profile))
            vr = prof["route"]
            if prof["free"] is not None:
                oop = prof
            if prof["unchecked"]:
                warnings.append({
                    "code": "profile_check_incomplete",
                    "message": "Contrôle du profil incomplet : "
                               + ", ".join(_PROFILE_REASON_TEXT[r] for r in prof["unchecked"]) + ".",
                    "reasons": prof["unchecked"],
                })

            if vr is not None:
                logger.info("valhalla: dist=%.2fkm snap_start=%.0fm snap_end=%.0fm",
                            vr["distance_km"], vr["snap_start_m"], vr["snap_end_m"])

            # validation snap + ghost route
            if vr is not None:
                direct_km = haversine_km(start[0], start[1], end[0], end[1])
                # ghost check: route quasi-nulle pour des points distants
                if vr["distance_km"] < 0.01 and direct_km > GHOST_ROUTE_MIN_DISTANCE_KM:
                    logger.warning("ghost route rejetee: %.3f km pour %.1f km vol d'oiseau",
                                   vr["distance_km"], direct_km)
                    vr = None
                # snap trop loin -> pas de route fiable
                elif vr["snap_end_m"] > SNAP_MAX_DISTANCE_M:
                    logger.warning("snap end trop loin: %.0fm > %.0fm",
                                   vr["snap_end_m"], SNAP_MAX_DISTANCE_M)
                    vr = None
                elif vr["snap_start_m"] > SNAP_MAX_DISTANCE_M:
                    logger.warning("snap start trop loin: %.0fm > %.0fm",
                                   vr["snap_start_m"], SNAP_MAX_DISTANCE_M)
                    vr = None

            # ghost: boucle (premier == dernier point a 10m pres)
            if vr is not None and len(vr["coords"]) >= 2:
                c0, cN = vr["coords"][0], vr["coords"][-1]
                if haversine_km(c0[0], c0[1], cN[0], cN[1]) * 1000 < 10:
                    logger.warning("ghost route: boucle (first~=last)")
                    vr = None

            # ghost: route avec < 3 points
            if vr is not None and len(vr["coords"]) < 3:
                logger.warning("ghost route: %d points seulement", len(vr["coords"]))
                vr = None

            if vr is not None:
                if is_detour_excessive(vr["distance_km"], start, end):
                    # cas C: detour -> raster, mais on garde vr pour tenter des ponts
                    strategy = "raster"
                    valhalla_result = vr
                else:
                    # cas A: route Valhalla OK
                    strategy = "network"
                    valhalla_result = vr
            elif (oop is not None and prof["route"] is None
                  and oop["free"]["snap_start_m"] <= SNAP_MAX_DISTANCE_M
                  and oop["free"]["snap_end_m"] <= SNAP_MAX_DISTANCE_M):
                # rien sur sentiers dans le profil : pas d'itineraire principal,
                # pas de bascule raster, l'itineraire hors profil en alternative signalee
                strategy = "out_of_profile"
            else:
                # CAS B: NoRoute / ghost / snap loin -> tenter hybride
                hybrid_info = find_network_exit(start, end, max_difficulty=max_diff)
                if hybrid_info is None:
                    hybrid_info = find_network_entry(start, end, max_difficulty=max_diff)
                if hybrid_info is not None:
                    strategy = "hybrid"
                else:
                    strategy = "raster"
        except ValhallaError:
            strategy = "raster"

    _progress(progress_callback, "network", 1.0)
    if strategy == "out_of_profile":
        alt = _out_of_profile_feature(oop["free"], oop["free_viol"], route_index=0)
        reasons = [r["reason"] for r in alt["properties"]["out_of_profile"]]
        warnings.append({
            "code": "no_route_in_profile",
            "message": "Aucun itinéraire sur sentiers dans votre profil. Itinéraire hors profil : "
                       + ", ".join(_PROFILE_REASON_TEXT[r] for r in reasons) + ".",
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
            "warnings": warnings,
        }
    logger.info("strategy=%s valhalla_up=%s hybrid_info=%s",
                strategy, valhalla_up, "exit" if hybrid_info and "exit_point" in hybrid_info
                else "entry" if hybrid_info else None)

    # -- 0b. tentative graphe GPX
    gpx_result = None
    if strategy != "network":
        _progress(progress_callback, "gpx_graph", 0)
        try:
            gpx_result = route_via_gpx(start, end)
            if gpx_result is not None:
                logger.info("gpx graph: coverage=%s, %.2fkm via %s",
                            gpx_result["coverage"], gpx_result["distance_km"],
                            gpx_result["gpx_sources"])
        except Exception as e:
            logger.warning("gpx graph echec: %s", e)
        _progress(progress_callback, "gpx_graph", 1.0)

    # GPX full coverage -> assembler Valhalla approche + GPX + Valhalla sortie
    if gpx_result is not None and gpx_result["coverage"] == "full" and valhalla_up:
        entry_p = gpx_result["entry_portal"]
        exit_p = gpx_result["exit_portal"]
        try:
            approach_vr = valhalla_route(start, entry_p["osm_coords"], max_difficulty=max_diff)
        except Exception:
            approach_vr = None
        try:
            egress_vr = valhalla_route(exit_p["osm_coords"], end, max_difficulty=max_diff)
        except Exception:
            egress_vr = None

        # valider que l'egress ne contourne pas tout le massif
        if egress_vr is not None and is_detour_excessive(
                egress_vr["distance_km"], exit_p["osm_coords"], end):
            logger.warning("gpx full: egress detour excessif (%.1fkm), drop",
                           egress_vr["distance_km"])
            egress_vr = None

        # valider que l'egress atteint bien la destination (snap_end_m)
        if egress_vr is not None and egress_vr.get("snap_end_m", 0) > SNAP_MAX_DISTANCE_M:
            logger.warning("gpx full: egress n'atteint pas la dest (snap=%.0fm), drop",
                           egress_vr["snap_end_m"])
            egress_vr = None

        if approach_vr is not None and is_detour_excessive(
                approach_vr["distance_km"], start, entry_p["osm_coords"]):
            logger.warning("gpx full: approach detour excessif (%.1fkm), drop",
                           approach_vr["distance_km"])
            approach_vr = None

        # valider que l'approach part bien du depart (snap_start_m)
        if approach_vr is not None and approach_vr.get("snap_start_m", 0) > SNAP_MAX_DISTANCE_M:
            logger.warning("gpx full: approach ne part pas du depart (snap=%.0fm), drop",
                           approach_vr["snap_start_m"])
            approach_vr = None

        # sans approach viable: verifier que le GPX part assez pres du depart
        # sinon degrader en partial (le raster fera start -> gpx_exit -> dest)
        if approach_vr is None and gpx_result["coverage"] == "full":
            entry_c = entry_p["gpx_coords"]
            entry_to_start_m = haversine_km(
                entry_c[0], entry_c[1], start[0], start[1]) * 1000
            if entry_to_start_m > SNAP_MAX_DISTANCE_M:
                logger.warning("gpx full -> partial: entry a %.0fm du depart "
                               "sans approach, raster prendra le relais",
                               entry_to_start_m)
                gpx_result = {**gpx_result, "coverage": "partial",
                              "gpx_exit_wgs84": exit_p["gpx_coords"]}

        # sans egress Valhalla: tenter le graphe local OSM (trail_graph)
        # avant de degrader en partial+raster
        if egress_vr is None and gpx_result["coverage"] == "full":
            exit_c = exit_p["gpx_coords"]
            exit_to_end_m = haversine_km(
                exit_c[0], exit_c[1], end[0], end[1]) * 1000

            # essayer trail_graph depuis la sortie GPX vers la destination
            if exit_to_end_m > 50:
                try:
                    from alpineroute.config import HYBRID_BBOX_MARGIN_M as _hbm
                    from alpineroute.routing.hybrid import reduce_bbox as _rbbox
                    _tail_bboxes = _rbbox(exit_c, end, margin_m=max(1000, _hbm // 2))
                    _tail_gdf = get_trail_gdf(_tail_bboxes["bbox_l93"])
                    _trail_route = route_via_trail_graph(_tail_gdf, exit_c, end)
                except Exception as e:
                    logger.warning("gpx full trail_graph echec: %s", e)
                    _trail_route = None

                if _trail_route is not None:
                    # trail graph reussi: assembler approach + GPX + trail
                    logger.info("gpx full: trail_graph egress OK (%.2fkm, snap=%.0f/%.0fm)",
                                _trail_route["distance_km"],
                                _trail_route["snap_start_m"], _trail_route["snap_end_m"])
                    # convertir trail_route en pseudo-valhalla pour assemble_gpx_route
                    egress_vr = {
                        "coords": _trail_route["coords"],
                        "distance_km": _trail_route["distance_km"],
                        "duration_s": _trail_route["duration_s"],
                        "snap_start_m": _trail_route["snap_start_m"],
                        "snap_end_m": _trail_route["snap_end_m"],
                    }
                else:
                    if exit_to_end_m > SNAP_MAX_DISTANCE_M:
                        logger.warning("gpx full -> partial: exit a %.0fm de dest, "
                                       "trail_graph echec, raster prendra le relais",
                                       exit_to_end_m)
                        gpx_result = {**gpx_result, "coverage": "partial",
                                      "gpx_exit_wgs84": exit_c}

        if gpx_result["coverage"] == "full" and (
                approach_vr is not None or egress_vr is not None):
            gpx_feature = assemble_gpx_route(approach_vr, gpx_result, egress_vr)
            _progress(progress_callback, "result", 0)

            saved_route_id = None
            if req.save:
                try:
                    props = gpx_feature["properties"]
                    route_data = {
                        "name": req.name,
                        "start_lat": req.start_lat, "start_lon": req.start_lon,
                        "end_lat": req.end_lat, "end_lon": req.end_lon,
                        "resolution": req.resolution, "month": req.month,
                        "acclimatized": req.acclimatized,
                        "distance_m": props["distance_km"] * 1000,
                        "dplus_m": props["dplus_m"], "dminus_m": props["dminus_m"],
                        "time_tobler_h": props["time_tobler_h"],
                        "glacier_pct": 0, "cost_total": 0,
                        "computation_time_s": 0,
                        "geojson": json.dumps(gpx_feature),
                    }
                    saved_route_id = save_route(DB_PATH, route_data)
                except Exception as e:
                    logger.warning("auto-save gpx_hybrid failed: %s", e)

            _progress(progress_callback, "result", 1.0)
            result = {
                "status": "ok",
                "route": gpx_feature,
                "computation_time_s": 0,
                "strategy": "gpx_hybrid",
                "valhalla_available": True,
                "layers_used": ["gpx_graph", "valhalla"],
                "coverage": "full",
            }
            if warnings:
                result["warnings"] = warnings
            if saved_route_id is not None:
                result["saved_route_id"] = saved_route_id
            return result

    # GPX partial coverage: raccorder les troncons Valhalla de chaque cote du gap
    if gpx_result is not None and gpx_result["coverage"] == "partial" and valhalla_up:
        _gpx_dir = gpx_result.get("direction", "forward")

        if _gpx_dir == "forward":
            # portail cote depart, GPX s'etend vers la dest
            entry_p = gpx_result["entry_portal"]
            gpx_exit = gpx_result.get("gpx_exit_wgs84")
            if entry_p and gpx_exit:
                try:
                    approach_vr = valhalla_route(start, entry_p["osm_coords"], max_difficulty=max_diff)
                except Exception:
                    approach_vr = None
                if approach_vr is not None and is_detour_excessive(
                        approach_vr["distance_km"], start, entry_p["osm_coords"]):
                    logger.warning("gpx fwd: approach detour excessif (%.1fkm), skip",
                                   approach_vr["distance_km"])
                    approach_vr = None
                if approach_vr is not None and approach_vr.get("snap_start_m", 0) > SNAP_MAX_DISTANCE_M:
                    logger.warning("gpx fwd: approach snap start trop loin (%.0fm), skip",
                                   approach_vr["snap_start_m"])
                    approach_vr = None

                if approach_vr is not None:
                    # tenter egress Valhalla depuis la sortie GPX
                    # si le reseau OSM reprend de l'autre cote du gap
                    egress_from_gpx = _try_valhalla_egress(gpx_exit, end, max_difficulty=max_diff)

                    if egress_from_gpx is not None:
                        # upgrade partial -> full: Valhalla + GPX + Valhalla
                        logger.info("gpx fwd->full: egress OK (%.2fkm, snap=%.0fm)",
                                    egress_from_gpx["distance_km"],
                                    egress_from_gpx.get("snap_start_m", 0))
                        gpx_feature = assemble_gpx_route(
                            approach_vr, gpx_result, egress_from_gpx)
                        _progress(progress_callback, "result", 0)
                        saved_route_id = None
                        if req.save:
                            try:
                                props = gpx_feature["properties"]
                                route_data = {
                                    "name": req.name,
                                    "start_lat": req.start_lat, "start_lon": req.start_lon,
                                    "end_lat": req.end_lat, "end_lon": req.end_lon,
                                    "resolution": req.resolution, "month": req.month,
                                    "acclimatized": req.acclimatized,
                                    "distance_m": props["distance_km"] * 1000,
                                    "dplus_m": props["dplus_m"],
                                    "dminus_m": props["dminus_m"],
                                    "time_tobler_h": props["time_tobler_h"],
                                    "glacier_pct": 0, "cost_total": 0,
                                    "computation_time_s": 0,
                                    "geojson": json.dumps(gpx_feature),
                                }
                                saved_route_id = save_route(DB_PATH, route_data)
                            except Exception as e:
                                logger.warning("auto-save gpx_hybrid: %s", e)
                        _progress(progress_callback, "result", 1.0)
                        result = {
                            "status": "ok",
                            "route": gpx_feature,
                            "computation_time_s": 0,
                            "strategy": "gpx_hybrid",
                            "valhalla_available": True,
                            "layers_used": ["gpx_graph", "valhalla"],
                            "coverage": "full",
                        }
                        if warnings:
                            result["warnings"] = warnings
                        if saved_route_id is not None:
                            result["saved_route_id"] = saved_route_id
                        return result

                    # pas d'egress Valhalla: tenter trail_graph
                    logger.info("gpx fwd: pas d'egress Valhalla, tentative trail_graph")
                    _trail_egress = None
                    try:
                        from alpineroute.config import HYBRID_BBOX_MARGIN_M as _hbm2
                        from alpineroute.routing.hybrid import reduce_bbox as _rbbox2
                        _t_bboxes = _rbbox2(gpx_exit, end, margin_m=max(1000, _hbm2 // 2))
                        _t_gdf = get_trail_gdf(_t_bboxes["bbox_l93"])
                        _trail_egress = route_via_trail_graph(_t_gdf, gpx_exit, end)
                    except Exception as e:
                        logger.warning("gpx fwd trail_graph echec: %s", e)

                    if _trail_egress is not None:
                        # upgrade: Valhalla + GPX + trail_graph
                        logger.info("gpx fwd->full via trail_graph: %.2fkm",
                                    _trail_egress["distance_km"])
                        _pseudo_egress = {
                            "coords": _trail_egress["coords"],
                            "distance_km": _trail_egress["distance_km"],
                            "duration_s": _trail_egress["duration_s"],
                            "snap_start_m": _trail_egress["snap_start_m"],
                            "snap_end_m": _trail_egress["snap_end_m"],
                        }
                        gpx_feature = assemble_gpx_route(
                            approach_vr, gpx_result, _pseudo_egress)
                        gpx_feature["properties"]["strategy"] = "gpx_trail_hybrid"
                        _progress(progress_callback, "result", 0)
                        saved_route_id = None
                        if req.save:
                            try:
                                props = gpx_feature["properties"]
                                route_data = {
                                    "name": req.name,
                                    "start_lat": req.start_lat, "start_lon": req.start_lon,
                                    "end_lat": req.end_lat, "end_lon": req.end_lon,
                                    "resolution": req.resolution, "month": req.month,
                                    "acclimatized": req.acclimatized,
                                    "distance_m": props["distance_km"] * 1000,
                                    "dplus_m": props["dplus_m"],
                                    "dminus_m": props["dminus_m"],
                                    "time_tobler_h": props["time_tobler_h"],
                                    "glacier_pct": 0, "cost_total": 0,
                                    "computation_time_s": 0,
                                    "geojson": json.dumps(gpx_feature),
                                }
                                saved_route_id = save_route(DB_PATH, route_data)
                            except Exception as e:
                                logger.warning("auto-save gpx_trail: %s", e)
                        _progress(progress_callback, "result", 1.0)
                        result = {
                            "status": "ok",
                            "route": gpx_feature,
                            "computation_time_s": 0,
                            "strategy": "gpx_trail_hybrid",
                            "valhalla_available": True,
                            "layers_used": ["gpx_graph", "valhalla", "trail_graph"],
                            "coverage": "full",
                        }
                        if warnings:
                            result["warnings"] = warnings
                        if saved_route_id is not None:
                            result["saved_route_id"] = saved_route_id
                        return result

                    # ni Valhalla ni trail_graph: fallback raster
                    strategy = "hybrid"
                    hybrid_info = {
                        "exit_point": gpx_exit,
                        "approach": approach_vr,
                        "snap_m": entry_p["snap_m"],
                        "_gpx_result": gpx_result,
                    }
                    valhalla_result = approach_vr
                    logger.info("gpx fwd: aucun egress, raster depuis "
                                "(%.5f,%.5f) -> dest", gpx_exit[0], gpx_exit[1])

        elif _gpx_dir == "reverse":
            # portail cote destination, GPX s'etend vers le depart
            exit_p = gpx_result["exit_portal"]
            gpx_entry = gpx_result.get("gpx_entry_wgs84")
            if exit_p and gpx_entry:
                # egress: portail -> destination
                egress_vr = _try_valhalla_egress(exit_p["osm_coords"], end, max_difficulty=max_diff)

                if egress_vr is not None:
                    # approach: start -> noeud GPX cote depart
                    try:
                        approach_vr = valhalla_route(start, gpx_entry, max_difficulty=max_diff)
                    except Exception:
                        approach_vr = None
                    if approach_vr is not None and is_detour_excessive(
                            approach_vr["distance_km"], start, gpx_entry):
                        approach_vr = None
                    if approach_vr is not None and approach_vr.get(
                            "snap_start_m", 0) > SNAP_MAX_DISTANCE_M:
                        approach_vr = None

                    if approach_vr is not None:
                        # full: Valhalla + GPX + Valhalla
                        logger.info("gpx rev->full: approach %.2fkm + egress %.2fkm",
                                    approach_vr["distance_km"],
                                    egress_vr["distance_km"])
                        gpx_feature = assemble_gpx_route(
                            approach_vr, gpx_result, egress_vr)
                        _progress(progress_callback, "result", 0)
                        saved_route_id = None
                        if req.save:
                            try:
                                props = gpx_feature["properties"]
                                route_data = {
                                    "name": req.name,
                                    "start_lat": req.start_lat, "start_lon": req.start_lon,
                                    "end_lat": req.end_lat, "end_lon": req.end_lon,
                                    "resolution": req.resolution, "month": req.month,
                                    "acclimatized": req.acclimatized,
                                    "distance_m": props["distance_km"] * 1000,
                                    "dplus_m": props["dplus_m"],
                                    "dminus_m": props["dminus_m"],
                                    "time_tobler_h": props["time_tobler_h"],
                                    "glacier_pct": 0, "cost_total": 0,
                                    "computation_time_s": 0,
                                    "geojson": json.dumps(gpx_feature),
                                }
                                saved_route_id = save_route(DB_PATH, route_data)
                            except Exception as e:
                                logger.warning("auto-save gpx_hybrid: %s", e)
                        _progress(progress_callback, "result", 1.0)
                        result = {
                            "status": "ok",
                            "route": gpx_feature,
                            "computation_time_s": 0,
                            "strategy": "gpx_hybrid",
                            "valhalla_available": True,
                            "layers_used": ["gpx_graph", "valhalla"],
                            "coverage": "full",
                        }
                        if warnings:
                            result["warnings"] = warnings
                        if saved_route_id is not None:
                            result["saved_route_id"] = saved_route_id
                        return result

                    # approach Valhalla impossible: raster start->gpx_entry + GPX + egress
                    strategy = "hybrid"
                    hybrid_info = {
                        "entry_point": gpx_entry,
                        "_gpx_result_reverse": gpx_result,
                        "_egress_vr": egress_vr,
                    }
                    logger.info("gpx rev: raster start->(%.5f,%.5f) + GPX + egress",
                                gpx_entry[0], gpx_entry[1])

    # -- cas network: pas besoin du pipeline raster
    if strategy == "network":
        _progress(progress_callback, "result", 0)
        feature = valhalla_to_geojson_feature(valhalla_result)

        # auto-save si demande
        saved_route_id = None
        if req.save:
            try:
                props = feature["properties"]
                route_data = {
                    "name": req.name,
                    "start_lat": req.start_lat,
                    "start_lon": req.start_lon,
                    "end_lat": req.end_lat,
                    "end_lon": req.end_lon,
                    "resolution": req.resolution,
                    "month": req.month,
                    "acclimatized": req.acclimatized,
                    "distance_m": props["distance_km"] * 1000,
                    "dplus_m": props["dplus_m"],
                    "dminus_m": props["dminus_m"],
                    "time_tobler_h": props["time_tobler_h"],
                    "glacier_pct": props["glacier_pct"],
                    "cost_total": props.get("cost_total"),
                    "computation_time_s": 0,
                    "geojson": json.dumps(feature),
                }
                saved_route_id = save_route(DB_PATH, route_data)
            except Exception as e:
                logger.warning("auto-save failed: %s", e)

        _progress(progress_callback, "result", 1.0)
        result = {
            "status": "ok",
            "route": feature,
            "computation_time_s": 0,
            "strategy": "network",
            "valhalla_available": True,
            "layers_used": ["valhalla"],
            "coverage": "full",
            "snap_start_m": round(valhalla_result.get("snap_start_m", 0), 1),
            "snap_end_m": round(valhalla_result.get("snap_end_m", 0), 1),
        }
        if oop is not None:
            alt = _out_of_profile_feature(oop["free"], oop["free_viol"], route_index=1)
            reasons = [r["reason"] for r in alt["properties"]["out_of_profile"]]
            result["routes"] = [feature, alt]
            result["n_routes"] = 2
            warnings.append({
                "code": "out_of_profile_alternative",
                "message": "Alternative hors profil : "
                           + ", ".join(_PROFILE_REASON_TEXT[r] for r in reasons) + ".",
                "reasons": reasons,
            })
        if warnings:
            result["warnings"] = warnings
        if saved_route_id is not None:
            result["saved_route_id"] = saved_route_id
        return result

    # -- pipeline raster (strategy = "raster" ou "hybrid" avec raster terminal)

    # -- 1. bbox
    _progress(progress_callback, "bbox")

    raster_start = start
    raster_end = end

    if strategy == "hybrid" and hybrid_info is not None:
        if "exit_point" in hybrid_info:
            raster_start = hybrid_info["exit_point"]
            raster_end = end
        else:
            raster_start = start
            raster_end = hybrid_info["entry_point"]
        logger.info("hybrid raster: start=(%.5f,%.5f) -> end=(%.5f,%.5f)",
                    raster_start[0], raster_start[1],
                    raster_end[0], raster_end[1])
        bboxes = reduce_bbox(raster_start, raster_end, margin_m=HYBRID_BBOX_MARGIN_M)
    else:
        bboxes = compute_bbox(start, end)

    bbox_l93 = bboxes["bbox_l93"]
    bbox_wgs84 = bboxes["bbox_wgs84"]

    logger.info("bbox L93: %s", bbox_l93)

    # estim rapide de la taille grille avant de telecharger
    width_m = bbox_l93["xmax"] - bbox_l93["xmin"]
    height_m = bbox_l93["ymax"] - bbox_l93["ymin"]
    est_pixels = int((width_m / req.resolution) * (height_m / req.resolution))

    if est_pixels > MAX_GRID_PIXELS:
        bbox_area = width_m * height_m
        rec_res = math.ceil(math.sqrt(bbox_area / MAX_GRID_PIXELS))
        raise GridTooLargeError(
            f"grille estimee trop grande: ~{est_pixels/1e6:.0f}M px "
            f"(max {MAX_GRID_PIXELS/1e6:.0f}M). "
            f"Reduire la zone ou augmenter la resolution (recommande: {rec_res}m+)."
        )

    use_aniso = getattr(req, 'anisotropic', False)
    if use_aniso and est_pixels > MAX_GRID_PIXELS_ANISO:
        bbox_area = width_m * height_m
        rec_res = math.ceil(math.sqrt(bbox_area / MAX_GRID_PIXELS_ANISO))
        raise GridTooLargeError(
            f"grille estimee trop grande pour le mode precis: ~{est_pixels/1e6:.0f}M px "
            f"(max {MAX_GRID_PIXELS_ANISO/1e6:.0f}M). "
            f"Resolution recommandee: {rec_res}m ou plus."
        )

    # -- 1b. cache surface de cout
    _progress(progress_callback, "cache", 0)
    cache_key = cost_cache_key(bbox_l93, req.resolution, req.month, req.acclimatized)
    cached = get_cached_cost(cache_key)
    _progress(progress_callback, "cache", 1.0)

    if cached is not None:
        # -- CACHE HIT : skip DEM/terrain/worldcover/glacier
        meta = cached["metadata"]
        logger.info("cost cache hit: key=%s, shape=%s, res=%.0fm, month=%d",
                    cache_key, meta.get("shape"), meta.get("resolution", 0),
                    meta.get("month", 0))

        # sauter les etapes DEM/terrain/worldcover/glacier/radiation dans la progression
        for skip_step in ("dem", "terrain", "worldcover", "glacier", "radiation"):
            _progress(progress_callback, skip_step, 1.0)

        dem_info = {"source": meta.get("dem_source", "unknown"),
                    "native_res_m": meta.get("dem_native_res_m")}
        dem = cached["dem"]
        slope_deg = cached["slope_deg"]
        glacier_mask = cached["glacier_mask"]
        nodata_mask = cached["nodata_mask"]
        transform = cached["transform"]
        cached_base = cached["cached_base"]

        # recalculer f_slope (Tobler) depuis slope_deg cache
        f_slope = compute_slope_cost(slope_deg)

        # trails/barriers/segments toujours frais (changent plus souvent)
        _progress(progress_callback, "osm", 0)
        trail_cost = _optional_layer("osm_trails", degraded, get_trail_cost,
                                     bbox_l93, transform, dem.shape, resolution=req.resolution)
        _progress(progress_callback, "osm", 0.5)
        barrier_masks = _optional_layer("osm_barriers", degraded, get_barrier_masks,
                                        bbox_l93, transform, dem.shape)
        _progress(progress_callback, "osm", 0.8)

        segments_loaded = False
        try:
            segments = load_segments_for_bbox(bbox_l93)
            if segments:
                seg_cost = rasterize_segments(segments, transform, dem.shape, resolution=req.resolution)
                trail_cost = merge_trail_layers(trail_cost, seg_cost)
                del seg_cost
                segments_loaded = True
        except Exception as e:
            logger.warning("segments terrain echec (non bloquant): %s", e)
            degraded.append("segments")
        _progress(progress_callback, "osm", 1.0)

        # assembler la surface complete depuis le cache
        _progress(progress_callback, "cost", 0)
        if use_aniso:
            base_cost = cached_base.copy()
            if trail_cost is not None:
                on_trail = trail_cost < 1.0
                trail_base = compute_altitude_cost(dem, req.acclimatized) * trail_cost
                base_cost = np.where(on_trail, trail_base, base_cost * trail_cost)
            base_cost[nodata_mask] = np.inf
            cost_for_display = f_slope * cached_base
            if trail_cost is not None:
                on_trail = trail_cost < 1.0
                trail_only = f_slope * compute_altitude_cost(dem, req.acclimatized) * trail_cost
                cost_for_display = np.where(on_trail, trail_only, cost_for_display * trail_cost)
            cost_for_display[nodata_mask] = NODATA_VALUE
        else:
            cost_for_display = f_slope * cached_base
            if trail_cost is not None:
                on_trail = trail_cost < 1.0
                trail_only = f_slope * compute_altitude_cost(dem, req.acclimatized) * trail_cost
                cost_for_display = np.where(on_trail, trail_only, cost_for_display * trail_cost)
            cost_for_display[nodata_mask] = NODATA_VALUE
            base_cost = None

        del cached_base, f_slope, slope_deg
        _progress(progress_callback, "cost", 1.0)

    else:
        # -- CACHE MISS : calcul depuis zero
        logger.info("cost cache miss: key=%s, calcul complet", cache_key)

        # -- 2. DEM download/mosaic
        _progress(progress_callback, "dem", 0)
        dem_cb = _wrap_dem_progress(progress_callback)
        dem_path = get_dem(bbox_l93, resolution=req.resolution,
                           progress_callback=dem_cb, bbox_wgs84=bbox_wgs84)
        _progress(progress_callback, "dem", 1.0)

        dem, profile, transform = load_dem(dem_path)
        dem_info = read_dem_source(dem_path)
        logger.info("MNT chargé: %s (%.1f MP), source %s", dem.shape, dem.size / 1e6, dem_info["source"])

        if dem.size > MAX_GRID_PIXELS:
            rec_res = math.ceil(math.sqrt(dem.size * req.resolution**2 / MAX_GRID_PIXELS))
            raise GridTooLargeError(
                f"grille trop grande: {dem.size/1e6:.0f}M px (max {MAX_GRID_PIXELS/1e6:.0f}M). "
                f"Reduire la zone ou passer a {rec_res}m+."
            )

        if use_aniso and dem.size > MAX_GRID_PIXELS_ANISO:
            rec_res = math.ceil(math.sqrt(dem.size * req.resolution**2 / MAX_GRID_PIXELS_ANISO))
            raise GridTooLargeError(
                f"grille trop grande pour le mode precis: {dem.size/1e6:.0f}M px "
                f"(max {MAX_GRID_PIXELS_ANISO/1e6:.0f}M). "
                f"Resolution recommandee: {rec_res}m ou plus."
            )

        # -- 3. terrain analysis
        _progress(progress_callback, "terrain", 0)
        slope, aspect = compute_slope_aspect(dem, req.resolution)
        _progress(progress_callback, "terrain", 0.7)
        roughness = compute_roughness(dem)
        _progress(progress_callback, "terrain", 1.0)

        # -- 4. worldcover
        _progress(progress_callback, "worldcover", 0)
        landcover = _optional_layer("landcover", degraded, get_landcover_cost,
                                    bbox_wgs84, bbox_l93, dem.shape, dst_transform=transform)
        _progress(progress_callback, "worldcover", 1.0)

        # -- 5. glacier
        _progress(progress_callback, "glacier", 0)
        glacier_mask = _optional_layer("glacier", degraded, get_glacier_mask,
                                       bbox_l93, transform, dem.shape)
        if glacier_mask is not None:
            n_gl = int(glacier_mask.sum())
            from alpineroute.config import (
                GLACIER_COST_FLAT, GLACIER_COST_MODERATE,
                GLACIER_COST_STEEP, GLACIER_COST_VERY_STEEP,
            )
            logger.info("glacier mask: %d px (%.1f%%), costs: flat=%.1f mod=%.1f "
                         "steep=%.1f vsteep=%.1f",
                         n_gl, 100 * n_gl / glacier_mask.size,
                         GLACIER_COST_FLAT, GLACIER_COST_MODERATE,
                         GLACIER_COST_STEEP, GLACIER_COST_VERY_STEEP)
        _progress(progress_callback, "glacier", 1.0)

        # -- 5c. radiation solaire (remplace f_aspect si dispo)
        _progress(progress_callback, "radiation", 0)
        radiation_cost = _optional_layer("radiation", degraded, get_radiation_cost,
                                         dem, slope, aspect, req.resolution,
                                         bbox_l93, bbox_wgs84, req.month)
        if radiation_cost is not None:
            logger.info("radiation: modele physique actif")
        else:
            logger.info("radiation: fallback sur f_aspect cosinus")
        _progress(progress_callback, "radiation", 1.0)

        # -- 5b. OSM trails + barriers
        _progress(progress_callback, "osm", 0)
        trail_cost = _optional_layer("osm_trails", degraded, get_trail_cost,
                                     bbox_l93, transform, dem.shape, resolution=req.resolution)
        if trail_cost is None:
            logger.warning("ATTENTION: trail_cost=None, aucun sentier OSM ne sera utilise pour le pathfinding")
        _progress(progress_callback, "osm", 0.5)
        barrier_masks = _optional_layer("osm_barriers", degraded, get_barrier_masks,
                                        bbox_l93, transform, dem.shape)
        _progress(progress_callback, "osm", 0.8)

        segments_loaded = False
        try:
            segments = load_segments_for_bbox(bbox_l93)
            if segments:
                seg_cost = rasterize_segments(segments, transform, dem.shape, resolution=req.resolution)
                trail_cost = merge_trail_layers(trail_cost, seg_cost)
                del seg_cost
                segments_loaded = True
                logger.info("segments terrain: %d segments merged", len(segments))
        except Exception as e:
            logger.warning("segments terrain echec (non bloquant): %s", e)
            degraded.append("segments")

        _progress(progress_callback, "osm", 1.0)

        _layers = []
        if trail_cost is not None: _layers.append("trails")
        if barrier_masks is not None: _layers.append("barriers")
        if glacier_mask is not None: _layers.append("glacier")
        logger.info("layers loaded: %s", _layers or "aucun")

        # -- 6. cost surface
        _progress(progress_callback, "cost", 0)

        # construire cached_base (sans Tobler, sans trails) pour le cache
        # inclut: altitude, radiation (ou aspect), glacier, rugosite, hillslope, landcover
        nodata_mask = (slope == NODATA_VALUE) | np.isnan(slope)
        slope_clean = np.where(nodata_mask, 0, slope)
        aspect_clean = np.where(nodata_mask, 0, aspect)
        rough_clean = np.where(nodata_mask, 0, roughness)
        dem_clean = np.where(nodata_mask, 0, dem)

        from alpineroute.cost.surface import (
            compute_altitude_cost as _f_alt,
            compute_aspect_cost as _f_aspect,
            compute_glacier_cost as _f_glacier,
            compute_roughness_cost as _f_rough,
            compute_hillslope_cost as _f_hillslope,
        )
        _f_exposure = radiation_cost if radiation_cost is not None else \
            _f_aspect(aspect_clean, slope_clean, dem_clean, req.month)
        _cached_base = (_f_alt(dem_clean, req.acclimatized)
                        * _f_exposure
                        * _f_glacier(glacier_mask, slope_clean)
                        * _f_rough(rough_clean)
                        * _f_hillslope(slope_clean))
        if landcover is not None:
            _cached_base *= landcover

        # sauvegarder le cache, sauf si une couche manque (sinon la panne reste figee 90 j)
        if degraded:
            logger.warning("cost cache non ecrit, couches degradees: %s", degraded)
        else:
            save_cost_cache(cache_key, _cached_base, slope, dem, glacier_mask,
                            nodata_mask, transform, bbox_l93, req.resolution, req.month,
                            extra_meta={"acclimatized": bool(req.acclimatized),
                                        "dem_source": dem_info["source"],
                                        "dem_native_res_m": dem_info["native_res_m"]})
        del _cached_base

        if use_aniso:
            base_cost, nodata_mask = build_base_cost(
                dem, slope, aspect, roughness, glacier_mask,
                month=req.month, acclimatized=req.acclimatized,
                landcover_cost=landcover, trail_cost=trail_cost,
                radiation_cost=radiation_cost,
            )
            cost_for_display, factors, _ = build_cost_surface(
                dem, slope, aspect, roughness, glacier_mask,
                month=req.month, acclimatized=req.acclimatized,
                landcover_cost=landcover, trail_cost=trail_cost,
                radiation_cost=radiation_cost,
            )
            del factors
        else:
            cost_for_display, factors, nodata_mask = build_cost_surface(
                dem, slope, aspect, roughness, glacier_mask,
                month=req.month, acclimatized=req.acclimatized,
                landcover_cost=landcover, trail_cost=trail_cost,
                radiation_cost=radiation_cost,
            )
            del factors
            base_cost = None

        del slope, aspect, roughness, landcover

    # resolution reelle = la plus grossiere entre la grille et la donnee source
    # (Copernicus reechantillonne a 1 m reste du 30 m)
    native_res = dem_info.get("native_res_m")
    dem_res = max(req.resolution, native_res) if native_res else req.resolution
    if dem_info["source"] == "copernicus_30m":
        warnings.append({
            "code": "dem_fallback",
            "message": "Pas de Lidar HD IGN sur cette zone : relief Copernicus 30 m, bien moins détaillé.",
        })

    # -- appliquer barrieres OSM
    if barrier_masks is not None:
        bmask = barrier_masks["barrier_mask"]
        smask = barrier_masks["stream_mask"]
        # barrieres -> infranchissable
        cost_for_display[bmask] = NODATA_VALUE
        if base_cost is not None:
            base_cost[bmask] = np.inf
        # ruisseaux -> penalite
        valid_stream = smask & (cost_for_display != NODATA_VALUE)
        cost_for_display[valid_stream] *= STREAM_CROSSING_PENALTY
        if base_cost is not None:
            valid_stream_base = smask & np.isfinite(base_cost)
            base_cost[valid_stream_base] *= STREAM_CROSSING_PENALTY
        logger.info("barriers: %d blocked, %d stream px", bmask.sum(), smask.sum())

    _progress(progress_callback, "cost", 1.0)

    # -- 6b. zones utilisateur
    _progress(progress_callback, "zones", 0)
    try:
        user_zones = list_zones(DB_PATH, active_only=True)
    except Exception as e:
        logger.warning("zones utilisateur echec (non bloquant): %s", e)
        degraded.append("user_zones")
        user_zones = []

    if user_zones:
        zone_grid = rasterize_user_zones(user_zones, transform, cost_for_display.shape)
        if zone_grid is not None:
            valid = cost_for_display != NODATA_VALUE
            cost_for_display[valid] *= zone_grid[valid]
            if base_cost is not None:
                valid_base = np.isfinite(base_cost)
                base_cost[valid_base] *= zone_grid[valid_base]
            logger.info("zones appliquees: %d zones actives", len(user_zones))
            del zone_grid
    _progress(progress_callback, "zones", 1.0)

    # cache le DEM pour le calque altitude front
    global _last_dem_surface
    _last_dem_surface = {
        "dem": dem.copy(),
        "bbox_wgs84": bbox_wgs84,
        "transform": transform,
        "shape": dem.shape,
    }

    # cache la surface de cout pour l'endpoint /cost-surface
    global _last_cost_surface
    _last_cost_surface = {
        "cost": cost_for_display.copy(),
        "bbox_wgs84": bbox_wgs84,
        "transform": transform,
        "shape": cost_for_display.shape,
    }

    # -- 6c. ponts raster (si Valhalla avait un detour)
    bridge_feature = None
    if valhalla_result is not None and strategy == "raster":
        try:
            detours = detect_detour_segments(valhalla_result)
            if detours:
                bridges = []
                for d in detours:
                    br = compute_raster_bridge(
                        d["start"], d["end"],
                        cost_for_display, transform, dem, glacier_mask, req.resolution)
                    bridges.append(br)
                if any(br is not None for br in bridges):
                    hybrid_coords = apply_bridges(valhalla_result, detours, bridges)
                    if hybrid_coords is not None:
                        # construire le feature GeoJSON depuis coords assemblees
                        bridge_feature = valhalla_to_geojson_feature(hybrid_coords)
                        bridge_feature["properties"]["strategy"] = "hybrid_bridge"
                        bridge_feature["properties"]["n_bridges"] = hybrid_coords.get("n_bridges", 0)
                        strategy = "hybrid_bridge"
        except Exception as e:
            logger.warning("ponts raster echec (fallback raster): %s", e)

    # -- 7. pathfinding
    _progress(progress_callback, "pathfinding", 0)

    # si ponts raster ont reussi, pas besoin du pathfinding complet
    if bridge_feature is not None:
        _progress(progress_callback, "pathfinding", 1.0)
        _progress(progress_callback, "result", 0)

        layers_used = ["dem", "terrain", "valhalla"]
        if trail_cost is not None:
            layers_used.append("osm_trails")
        if segments_loaded:
            layers_used.append("segments")
        if glacier_mask is not None:
            layers_used.append("glacier")

        saved_route_id = None
        if req.save:
            try:
                props = bridge_feature["properties"]
                route_data = {
                    "name": req.name,
                    "start_lat": req.start_lat, "start_lon": req.start_lon,
                    "end_lat": req.end_lat, "end_lon": req.end_lon,
                    "resolution": req.resolution, "month": req.month,
                    "acclimatized": req.acclimatized,
                    "distance_m": props["distance_km"] * 1000,
                    "dplus_m": props["dplus_m"], "dminus_m": props["dminus_m"],
                    "time_tobler_h": props["time_tobler_h"],
                    "glacier_pct": props["glacier_pct"],
                    "cost_total": props.get("cost_total"),
                    "computation_time_s": 0,
                    "geojson": json.dumps(bridge_feature),
                }
                saved_route_id = save_route(DB_PATH, route_data)
            except Exception as e:
                logger.warning("auto-save bridge failed: %s", e)

        _progress(progress_callback, "result", 1.0)
        result = {
            "status": "ok",
            "route": bridge_feature,
            "computation_time_s": 0,
            "strategy": "hybrid_bridge",
            "valhalla_available": True,
            "layers_used": layers_used,
        }
        if saved_route_id is not None:
            result["saved_route_id"] = saved_route_id
        return result

    start_row, start_col, _, _ = wgs84_to_pixel(
        raster_start[0], raster_start[1], transform, cost_for_display.shape)
    end_row, end_col, _, _ = wgs84_to_pixel(
        raster_end[0], raster_end[1], transform, cost_for_display.shape)

    start_rc = (start_row, start_col)
    end_rc = (end_row, end_col)

    if use_aniso:
        # pathfinding anisotrope
        if req.n_alternatives > 0:
            all_results = run_aniso_alternatives(
                dem, base_cost, start_rc, end_rc,
                req.resolution, n_alt=req.n_alternatives)
        else:
            pc, pc_cost, dt = dijkstra_anisotropic(
                dem, base_cost, start_rc, end_rc, req.resolution)
            all_results = [(pc, pc_cost, dt)]
        del base_cost
    else:
        # pathfinding isotrope classique
        cost_grid = prepare_cost_grid(cost_for_display)
        if req.n_alternatives > 0:
            all_results = run_pathfinding_alternatives(
                cost_grid, start_rc, end_rc, n_alt=req.n_alternatives,
                resolution=req.resolution)
        else:
            pc, pc_cost, dt = run_pathfinding(cost_grid, start_rc, end_rc)
            all_results = [(pc, pc_cost, dt)]
        del cost_grid

    del cost_for_display

    if len(all_results) == 0 or len(all_results[0][0]) == 0:
        raise RuntimeError("pathfinding a retourne un chemin vide")

    _progress(progress_callback, "pathfinding", 1.0)

    # -- 8. construction des features
    _progress(progress_callback, "result", 0)

    routes = []
    total_dt = 0
    for i, (path_coords, path_cost, dt) in enumerate(all_results):
        if len(path_coords) == 0:
            continue
        feature, stats = _build_route_feature(
            path_coords, dem, transform, glacier_mask,
            dem_res, route_index=i, path_cost=path_cost)
        routes.append(feature)
        total_dt += dt

    # assemblage hybrid si CAS B
    if strategy == "hybrid" and hybrid_info is not None and routes:
        raster_feature = routes[0]
        gpx_partial = hybrid_info.get("_gpx_result")

        if gpx_partial is not None:
            # GPX partial: Valhalla approche + GPX milieu + raster fin
            assembled = assemble_gpx_route(
                hybrid_info["approach"], gpx_partial, None)
            # concatener le raster apres le GPX
            gpx_geojson_coords = assembled["geometry"]["coordinates"]
            raster_coords = raster_feature["geometry"]["coordinates"]
            merged = gpx_geojson_coords + raster_coords
            assembled["geometry"]["coordinates"] = merged
            r_props = raster_feature["properties"]
            a_props = assembled["properties"]
            a_props["distance_km"] = round(
                a_props["distance_km"] + r_props.get("distance_km", 0), 2)
            a_props["dplus_m"] = round(
                a_props["dplus_m"] + r_props.get("dplus_m", 0))
            a_props["dminus_m"] = round(
                a_props["dminus_m"] + r_props.get("dminus_m", 0))
            a_props["time_tobler_h"] = round(
                a_props["time_tobler_h"] + r_props.get("time_tobler_h", 0), 1)
            a_props["glacier_pct"] = r_props.get("glacier_pct", 0)
            a_props["n_points"] = len(merged)
            a_props["strategy"] = "gpx_hybrid"
            routes[0] = assembled
            logger.info("gpx partial assembled: Valhalla + GPX + raster")
        elif hybrid_info.get("_gpx_result_reverse") is not None:
            # reverse partial: raster start->gpx_entry + GPX + Valhalla egress
            gpx_rev = hybrid_info["_gpx_result_reverse"]
            egress_vr = hybrid_info["_egress_vr"]
            # assembler GPX + egress (sans approach, le raster fait office)
            assembled = assemble_gpx_route(None, gpx_rev, egress_vr)
            # prepend le raster
            raster_coords = raster_feature["geometry"]["coordinates"]
            gpx_egress_coords = assembled["geometry"]["coordinates"]
            merged = raster_coords + gpx_egress_coords
            assembled["geometry"]["coordinates"] = merged
            r_props = raster_feature["properties"]
            a_props = assembled["properties"]
            a_props["distance_km"] = round(
                a_props["distance_km"] + r_props.get("distance_km", 0), 2)
            a_props["dplus_m"] = round(
                a_props["dplus_m"] + r_props.get("dplus_m", 0))
            a_props["dminus_m"] = round(
                a_props["dminus_m"] + r_props.get("dminus_m", 0))
            a_props["time_tobler_h"] = round(
                a_props["time_tobler_h"] + r_props.get("time_tobler_h", 0), 1)
            a_props["glacier_pct"] = r_props.get("glacier_pct", 0)
            a_props["n_points"] = len(merged)
            a_props["strategy"] = "gpx_hybrid"
            routes[0] = assembled
            logger.info("gpx reverse assembled: raster + GPX + Valhalla egress")
        elif "exit_point" in hybrid_info:
            assembled = assemble_route(
                hybrid_info["approach"]["coords"],
                raster_feature,
                hybrid_info["exit_point"],
                valhalla_stats=hybrid_info["approach"],
                order="valhalla_first")
            routes[0] = assembled
        else:
            assembled = assemble_route(
                hybrid_info["continuation"]["coords"],
                raster_feature,
                hybrid_info["entry_point"],
                valhalla_stats=hybrid_info["continuation"],
                order="raster_first")
            routes[0] = assembled

    _progress(progress_callback, "result", 0.5)

    # -- 9. auto-save route optimale
    saved_route_id = None
    if req.save and routes:
        try:
            optimal = routes[0]
            props = optimal["properties"]
            route_data = {
                "name": req.name,
                "start_lat": req.start_lat,
                "start_lon": req.start_lon,
                "end_lat": req.end_lat,
                "end_lon": req.end_lon,
                "resolution": req.resolution,
                "month": req.month,
                "acclimatized": req.acclimatized,
                "distance_m": props["distance_km"] * 1000,
                "dplus_m": props["dplus_m"],
                "dminus_m": props["dminus_m"],
                "time_tobler_h": props["time_tobler_h"],
                "glacier_pct": props["glacier_pct"],
                "cost_total": props.get("cost_total"),
                "computation_time_s": round(total_dt, 1),
                "geojson": json.dumps(optimal),
            }
            saved_route_id = save_route(DB_PATH, route_data)
        except Exception as e:
            # save fail = pas bloquant, on log et on continue
            logger.warning("auto-save failed: %s", e)

    _progress(progress_callback, "result", 1.0)

    # warning isotrope
    if not use_aniso and routes:
        dplus = routes[0]["properties"]["dplus_m"]
        dminus = routes[0]["properties"]["dminus_m"]
        if max(dplus, dminus) > ISOTROPIC_WARNING_DPLUS_M:
            warnings.append({
                "code": "isotropic_mode",
                "message": (f"Mode isotrope avec D+={dplus:.0f}m / D-={dminus:.0f}m : "
                            "le mode precis (anisotrope) donnerait un meilleur resultat "
                            "car il distingue montee et descente."),
            })

    if degraded:
        warnings.append(_layers_warning(degraded))

    layers_used = ["dem", "terrain"]
    if trail_cost is not None:
        layers_used.append("osm_trails")
    if barrier_masks is not None:
        layers_used.append("osm_barriers")
    if segments_loaded:
        layers_used.append("segments")
    if glacier_mask is not None:
        layers_used.append("glacier")
    if strategy == "hybrid":
        layers_used.append("valhalla")
    if gpx_result is not None:
        layers_used.append("gpx_graph")

    # coverage status
    if not valhalla_up:
        coverage = "none"
    elif strategy in ("hybrid", "network"):
        coverage = "full"
    else:
        coverage = "partial"

    # si GPX partial a ete utilise, overrider la strategy
    effective_strategy = strategy
    if (gpx_result is not None and gpx_result["coverage"] == "partial"
            and hybrid_info is not None and "_gpx_result" in hybrid_info):
        effective_strategy = "gpx_hybrid"

    result = {
        "status": "ok",
        "route": routes[0] if routes else None,
        "computation_time_s": round(total_dt, 1),
        "strategy": effective_strategy,
        "valhalla_available": valhalla_up,
        "layers_used": layers_used,
        "degraded_layers": degraded,
        "dem_source": dem_info["source"],
        "dem_resolution_m": dem_res,
        "coverage": coverage,
    }

    # snap si Valhalla a ete consulte
    if valhalla_result is not None:
        result["snap_start_m"] = round(valhalla_result.get("snap_start_m", 0), 1)
        result["snap_end_m"] = round(valhalla_result.get("snap_end_m", 0), 1)

    if warnings:
        result["warnings"] = warnings

    if len(routes) > 1:
        result["routes"] = routes
        result["n_routes"] = len(routes)

    if saved_route_id is not None:
        result["saved_route_id"] = saved_route_id

    return result
