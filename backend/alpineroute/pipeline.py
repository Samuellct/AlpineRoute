# pipeline integre -- chaine bout-en-bout de la requete au GeoJSON
# six etages : plan reseau -> terrain -> cout -> chemin -> assemblage -> sauvegarde
# terrain, cout et chemin passent deux fois : zone entiere a 5 m, puis couloir a 1 ou 2 m

import json
import logging
import math
import sqlite3
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from alpineroute.config import (
    FINE_RESOLUTIONS, CORRIDOR_BUFFERS_M, BRIDGE_BBOX_MARGIN_M,
    MAX_ROUTE_POINTS_API, NODATA_VALUE, DB_PATH, STEEP_DEG, STREAM_CROSSING_PENALTY,
    VALHALLA_DETOUR_THRESHOLD, SNAP_MAX_DISTANCE_M, GHOST_ROUTE_MIN_DISTANCE_KM, HYBRID_BBOX_MARGIN_M,
    VALHALLA_COVERAGE_BBOX, JUNCTION_RADIUS_M, JUNCTION_RESOLUTION_M, JUNCTION_TRACED_M, JUNCTION_GAP_M,
    DETOUR_MAX_SLOWDOWN, DETOUR_HIKING_SLOWDOWN, DETOUR_SERVED_M, DETOUR_CHECK_RATIO, JUNCTION_STEEP_FACTOR,
    JUNCTION_STEEP_MAX_M, ENDPOINT_CLEAR_M, GLACIER_TOUCH_M, UNGRADED_STEEP_DEG, UNGRADED_WARN_KM,
    SNOW_POSSIBLE_ABOVE_M, CLOSED_FACTOR,
)
from alpineroute.utils import (
    compute_bbox, wgs84_to_pixel,
    compute_path_stats, reproject_to_wgs84, wgs84_to_l93,
    RouteNotFoundError,
)
from alpineroute.dem.download import get_dem
from alpineroute.dem.edition import clamp_bbox, has_terrain, read_terrain
from alpineroute.dem.grid import fine_resolution, fit_grid, window_around, window_bboxes
from alpineroute.dem.terrain import compute_slope_aspect, compute_roughness
from alpineroute.cost.landcover import get_lake_mask, get_landcover_cost
from alpineroute.cost.glacier import get_glacier_mask, load_glaciers
from alpineroute.cost.surface import build_terrain_base, compose_cost
from alpineroute.cost.trails import get_trail_cost
from alpineroute.cost.protected import forbidden_mask
from alpineroute.cost.barriers import get_barrier_masks
from alpineroute.cost.steep import open_ends, slope_limits, steep_passages, steep_walls
from alpineroute.cost.zones import exclude_rings, is_forbidden, rasterize_user_zones, usable, zone_area
from alpineroute.cost.cache import cost_cache_key, get_cached_cost, save_cost_cache
from alpineroute.routing.pathfinding import corridor, run_alternatives, run_pathfinding
from alpineroute.routing.network import (
    data_mismatch, valhalla_available, valhalla_route, is_detour_excessive, haversine_km,
)
from alpineroute.routing.hybrid import (
    valhalla_to_geojson_feature, detect_detour_segments,
    compute_raster_bridge, apply_bridges,
    assemble_route, reduce_bbox,
    find_network_exit, find_network_entry,
    assemble_gpx_route, shift_passage, thin_origins, with_access,
)
from alpineroute.routing import check
from alpineroute.routing.gpx_graph import route_via_gpx
from alpineroute.routing.junction import best_pairs, reach
from alpineroute.routing.summary import moving_hours, served_by_trails, summarize
from alpineroute.routing.trail_graph import route_via_trail_graph
from alpineroute.routing.profile import (
    MAX_GRADE, route_with_profile, max_difficulty as profile_max_difficulty, unchecked_km,
    via_ferrata_way_ids, summarize as summarize_violations,
)
from alpineroute.cost.trails import get_trail_gdf
from alpineroute.alpine.segments import (
    load_segments_for_bbox, rasterize_segments, merge_trail_layers,
)
from alpineroute.db.crud import list_zones, save_route
from alpineroute.utils import ValhallaError

logger = logging.getLogger(__name__)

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
    "osm": 5,
    "cost": 5,
    "zones": 2,
    "pathfinding": 22,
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


def _wrap_dem_progress(callback):
    """Convertit le callback get_dem(step, i, n) en progress global."""
    if callback is None:
        return None

    def _dem_cb(step, current, total):
        pct = current / total if total > 0 else 0
        _progress(callback, "dem", pct)

    return _dem_cb


class ProgressReporter:
    def __init__(self, callback=None):
        self.callback = callback
        self.last = 0

    def _emit(self, pct, step):
        # la passe fine refait les memes etapes : la barre ne recule jamais
        self.last = max(self.last, pct)
        self.callback(self.last, step)

    def __call__(self, step, pct=1.0):
        _progress(self.callback and self._emit, step, pct)

    def dem_callback(self):
        return _wrap_dem_progress(self.callback and self._emit)


# ---- objets qui circulent entre les etages ----

@dataclass
class Ctx:
    req: object
    start: tuple
    end: tuple
    profile: object
    max_diff: Optional[int]
    progress: ProgressReporter
    warnings: list = field(default_factory=list)
    degraded: list = field(default_factory=list)
    fallbacks: list = field(default_factory=list)   # replis pris, dans l'ordre
    resolution: Optional[float] = None   # maille du calcul : demandee, sinon choisie par fit_grid
    beyond_factor: float = 1.0      # surcout hors sentier au-dela de la pente du profil
    free: bool = False          # vrai : le profil ne ferme plus rien, tout est signale
    opened: bool = False        # vrai : hors sentier permis sur relief a 30 m et en espace interdit, et signale
    closed: bool = False        # du terrain de ce genre a ete ferme pendant ce calcul
    coarse_outside: bool = False    # hors de l'edition, le relief venait de Copernicus
    zones: Optional[list] = None    # zones actives de l'utilisateur, lues une fois par calcul

    def __post_init__(self):
        if self.resolution is None:
            self.resolution = self.req.resolution

    @property
    def trail_max_grade(self):
        """Sentiers plus durs traites comme du terrain nu."""
        return None if self.free else self.max_diff

    def fallback(self, frm, to, reason):
        logger.info("repli %s -> %s : %s", frm, to, reason)
        self.fallbacks.append({"from": frm, "to": to, "reason": reason})

    def degrade(self, layer):
        if layer not in self.degraded:
            self.degraded.append(layer)


@dataclass
class HybridLeg:
    """Raccord reseau + raster. kind : exit (reseau puis raster), entry (raster puis reseau),
    gpx_forward (reseau + GPX puis raster), gpx_reverse (raster puis GPX + reseau)."""
    kind: str
    point: tuple            # bout du raster cote reseau
    valhalla: Optional[dict]
    gpx: Optional[dict] = None

    @property
    def raster_starts_here(self):
        return self.kind in ("exit", "gpx_forward")


@dataclass
class NetworkPlan:
    strategy: str = "raster"
    valhalla_up: bool = False
    valhalla_result: Optional[dict] = None
    hybrid: Optional[HybridLeg] = None
    gpx_result: Optional[dict] = None
    network: Optional[dict] = None   # route reseau complete, gardee pour comparer
    oop: Optional[dict] = None
    refused: Optional[dict] = None   # trace GPX hors profil, gardee en alternative signalee
    done: Optional[dict] = None   # resultat final si le reseau suffit


@dataclass
class TerrainBundle:
    bbox_l93: dict
    bbox_wgs84: dict
    dem: np.ndarray
    transform: object
    dem_info: dict
    dem_res: float
    slope: np.ndarray
    base: np.ndarray        # s/m hors sentier (= le cache)
    nodata_mask: np.ndarray
    glacier_mask: Optional[np.ndarray]
    trail_cost: Optional[np.ndarray]
    barrier_masks: Optional[dict]
    segments_loaded: bool
    glacier_trail: Optional[np.ndarray] = None   # segment enregistre, sans sentier OSM, sur glacier
    ferrata: Optional[np.ndarray] = None    # segments de via ferrata, si le profil les exclut
    segment_cells: Optional[np.ndarray] = None   # segment enregistre, sans sentier OSM
    coarse: Optional[np.ndarray] = None     # relief a 30 m, pente non verifiee

    def drop_cost_inputs(self):
        # plus utiles une fois le cout compose, on libere avant le pathfinding
        self.base = self.nodata_mask = None

    @property
    def on_trail(self):
        return None if self.trail_cost is None else self.trail_cost < 1.0


@dataclass
class RasterPass:
    """Une grille prete pour le moteur."""
    terrain: TerrainBundle
    cost: np.ndarray        # s/m a plat ; inf = mur
    start_rc: tuple
    end_rc: tuple
    resolution: float


# ---- petits outils ----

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


# --- zones personnelles ---

def _user_zones(ctx):
    if ctx.zones is None:
        try:
            ctx.zones = list_zones(DB_PATH, active_only=True)
        except (sqlite3.Error, OSError) as e:
            logger.warning("zones utilisateur echec (non bloquant): %s", e)
            ctx.degrade("user_zones")
            ctx.zones = []
        bad = [z for z in ctx.zones if not usable(z)]
        if bad:
            ctx.zones = [z for z in ctx.zones if z not in bad]
            ctx.warnings.append({"code": "zone_skipped",
                                 "message": "Zones ignorées, contour illisible : "
                                            + ", ".join(z["name"] for z in bad) + ". À redessiner."})
    return ctx.zones


def _forbidden(ctx):
    """Emprise des zones interdites, None s'il n'y en a pas."""
    zones = [z for z in _user_zones(ctx) if is_forbidden(z)]
    return zone_area(zones) if zones else None


def _in_forbidden(ctx, point):
    area = _forbidden(ctx)
    return area is not None and check.around([point], 1).intersects(area)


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


PROFILE_REASON_TEXT = {
    "grade": "cotation au-dessus du profil",
    "via_ferrata": "via ferrata",
    "glacier": "glacier",
    "slope": "pente trop raide",
    "zone": "zone interdite",
    "unverified_slope": "pente non vérifiée",
    "protected": "hors sentier interdit",
}


def _out_of_profile_feature(free, free_viol, route_index):
    f = valhalla_to_geojson_feature(free, route_index=route_index)
    props = f["properties"]
    props["is_optimal"] = False
    props["out_of_profile"] = summarize_violations(free_viol)
    return f


def _fr(v):
    return f"{v:.1f}".replace(".", ",")


def _reasons_text(reasons):
    return ", ".join(PROFILE_REASON_TEXT[r] for r in reasons)


# couches optionnelles : panne = calcul sans elle + avertissement, et pas de cache
_LAYER_LABELS = {
    "relief": "une partie du relief",
    "junctions": "raccords au sentier",
    "gpx_graph": "traces GPX",
    "summary": "durée et ensoleillement",
    "landcover": "occupation du sol",
    "glacier": "glaciers",
    "osm_trails": "sentiers OSM",
    "osm_barriers": "obstacles OSM",
    "segments": "segments enregistrés",
    "user_zones": "zones personnelles",
    "protected": "espaces protégés",
}


def _optional_layer(name, degraded, fn, *args, **kwargs):
    """Appelle fn ; si ca plante, note la couche dans degraded et renvoie None."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        logger.warning("couche %s indisponible (non bloquant): %s", name, e)
        if name not in degraded:
            degraded.append(name)
        return None


def _layers_warning(degraded):
    labels = ", ".join(_LAYER_LABELS.get(n, n) for n in degraded)
    return {
        "code": "layer_unavailable",
        "message": f"Calcul fait sans : {labels} (source indisponible).",
        "layers": list(degraded),
    }


def _build_route_feature(path_coords, dem, transform, glacier_mask,
                         resolution, route_index=0, path_cost=0, origins=None):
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
        origins = origins and thin_origins(origins, idx.tolist())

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
            "origins": origins or ["offtrail"] * len(coordinates),
        },
    }

    return feature, stats


def _path_origins(path, terrain):
    """Origine de chaque cellule du chemin : le sentier qui l'a ouverte, sinon hors sentier."""
    r, c = path[:, 0], path[:, 1]
    kinds = np.full(len(path), "offtrail", dtype=object)
    for mask, kind in ((terrain.on_trail, "osm"), (terrain.segment_cells, "gpx"), (terrain.ferrata, "via_ferrata")):
        if mask is not None:
            kinds[mask[r, c]] = kind
    return kinds.tolist()


def _route_is_usable(route):
    if not route:
        return False
    coords = route.get("geometry", {}).get("coordinates") or []
    return len(coords) >= 2 and route.get("properties", {}).get("distance_km", 0) > 0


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


# ==== etage 1 : plan reseau (Valhalla, profil, graphe GPX) ====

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
        off = ~p.terrain.on_trail[path[1:, 0], path[1:, 1]]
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
        "passages": steep_passages(path, t.slope, STEEP_DEG, p.resolution, t.on_trail),
        "off_m": _off_trail_m(path, p),
        "origins": props["origins"][:1] + (props["origins"] if inner else []) + props["origins"][-1:],
        "beyond_m": 0,
    }


def _slope_beyond_m(ctx, path, p):
    """Metres hors sentier plus raides que le profil."""
    found = steep_passages(path, p.terrain.slope, slope_limits(ctx.profile)[0], p.resolution, p.terrain.on_trail)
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


def _line(vr):
    z = vr.get("elevations") or [None] * len(vr["coords"])
    return [[lo, la, h] for (la, lo), h in zip(vr["coords"], z)]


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


# ==== etage 2 : terrain (MNT, derivees, couches) ====

def _raster_endpoints(ctx, plan):
    h = plan.hybrid
    if plan.strategy != "hybrid" or h is None:
        return ctx.start, ctx.end
    rs, re_ = (h.point, ctx.end) if h.raster_starts_here else (ctx.start, h.point)
    logger.info("hybrid raster: start=(%.5f,%.5f) -> end=(%.5f,%.5f)", rs[0], rs[1], re_[0], re_[1])
    return rs, re_


def _osm_layers(ctx, bbox_l93, transform, shape, glacier_mask=None):
    """Sentiers, obstacles OSM et segments enregistres, toujours frais (hors cache)."""
    req = ctx.req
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
        if ctx.profile is not None and not getattr(ctx.profile, "climbing", False):
            iron = [s for s in segments if s["segment_type"] == "via_ferrata"]
            if ctx.free and iron:
                ferrata = rasterize_segments(iron, transform, shape, resolution=ctx.resolution) < 1.0
            elif iron:
                segments = [s for s in segments if s not in iron]
        if segments:
            seg_cost = rasterize_segments(segments, transform, shape, resolution=ctx.resolution)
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
                "native_res_m": meta.get("dem_native_res_m")}
    return dict(dem=cached["dem"], transform=cached["transform"], dem_info=dem_info,
                slope=cached["slope_deg"], base=cached["cached_base"],
                nodata_mask=cached["nodata_mask"], glacier_mask=cached["glacier_mask"],
                coarse=cached.get("coarse"))


def _load_dem(ctx, bbox_l93, bbox_wgs84):
    req = ctx.req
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
            {"source": got.source, "native_res_m": got.native_res_m})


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
    req = ctx.req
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
                                    "dem_native_res_m": dem_info["native_res_m"]}, coarse=coarse)
    layers = dict(dem=dem, transform=transform, dem_info=dem_info, slope=slope, base=base,
                  nodata_mask=nodata_mask, glacier_mask=glacier_mask, coarse=coarse)
    return layers, osm


def build_terrain(ctx, bbox_l93, bbox_wgs84):
    """Etage 2 : MNT et couches, depuis le cache de cout si possible. -> TerrainBundle"""
    req = ctx.req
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
    trail_cost, barrier_masks, segments_loaded, glacier_trail, ferrata, segment_cells = osm
    return TerrainBundle(bbox_l93=bbox_l93, bbox_wgs84=bbox_wgs84, dem_res=dem_res,
                         trail_cost=trail_cost, barrier_masks=barrier_masks,
                         segments_loaded=segments_loaded, glacier_trail=glacier_trail, ferrata=ferrata, segment_cells=segment_cells,
                         **layers)


# ==== etage 3 : surface de cout ====

def _apply_barriers(cost, barrier_masks):
    bmask = barrier_masks["barrier_mask"]
    smask = barrier_masks["stream_mask"]
    # barrieres -> infranchissable, ruisseaux -> penalite
    cost[bmask] = np.inf
    cost[smask] *= STREAM_CROSSING_PENALTY
    logger.info("barriers: %d blocked, %d stream px", bmask.sum(), smask.sum())


def _apply_zones(ctx, cost, transform):
    ctx.progress("zones", 0)
    user_zones = _user_zones(ctx)
    if user_zones:
        # sans issue autrement, une zone interdite redevient tres chere, et le trace est signale
        zone_grid = rasterize_user_zones(user_zones, transform, cost.shape, walls=not ctx.free)
        if zone_grid is not None:
            cost *= zone_grid
            logger.info("zones appliquees: %d zones actives", len(user_zones))
    ctx.progress("zones", 1.0)


def build_cost(ctx, terrain):
    """Etage 3 : une seule composition du cout (hit et miss), obstacles, zones. -> grille, inf = mur"""
    req = ctx.req
    cost = compose_cost(terrain.base, terrain.slope, terrain.nodata_mask, terrain.trail_cost,
                        terrain.glacier_trail)
    if terrain.barrier_masks is not None:
        _apply_barriers(cost, terrain.barrier_masks)
    ctx.progress("cost", 1.0)
    _apply_zones(ctx, cost, terrain.transform)
    return cost


def _block_glaciers(ctx, cost, glacier_mask, start_rc, end_rc):
    """Profil sans glacier : le glacier devient un mur, sauf aux abords du depart et de l'arrivee."""
    if glacier_mask is None or ctx.profile is None or ctx.free or getattr(ctx.profile, "glacier", False):
        return
    cost[open_ends(glacier_mask.copy(), (start_rc, end_rc), ctx.resolution)] = np.inf


def _block_steep(ctx, cost, terrain, start_rc, end_rc):
    """Hors sentier, la pente au-dela du profil devient un mur. Hors profil, restent les limites de l'alpinisme."""
    if ctx.profile is None:
        return
    walls = steep_walls(terrain.slope, None if ctx.free else ctx.profile, ctx.resolution,
                        terrain.on_trail, (start_rc, end_rc))
    logger.info("pente hors profil: %.1f%% de la zone", 100 * walls.mean())
    cost[walls] = np.inf


def _close_unverified(ctx, cost, terrain, start_rc, end_rc):
    """Hors sentier, ferme le relief a 30 m (il efface des barres rocheuses) et les espaces ou ce profil n'a
    pas le droit de quitter les sentiers. Rouvert, ce terrain reste plus cher : en faire le moins possible."""
    shut = _optional_layer("protected", ctx.degraded, forbidden_mask, terrain.bbox_l93, terrain.transform,
                           cost.shape, ctx.profile)
    if terrain.coarse is not None:
        shut = terrain.coarse if shut is None else shut | terrain.coarse
    if shut is None:
        return
    if terrain.on_trail is not None:
        shut = shut & ~terrain.on_trail
    if ctx.opened or ctx.free:
        cost[shut] *= CLOSED_FACTOR
        return
    shut = open_ends(shut.copy(), (start_rc, end_rc), ctx.resolution)
    ctx.closed = ctx.closed or bool(shut.any())
    cost[shut] = np.inf


def _keep_layers(layers_out, p):
    # calques dev du calcul : rattaches a l'appelant (le job), jamais en global
    if layers_out is not None:
        layers_out["cost"] = (np.where(np.isfinite(p.cost), p.cost, NODATA_VALUE), p.terrain.bbox_wgs84)
        layers_out["altitude"] = (p.terrain.dem, p.terrain.bbox_wgs84)


# ==== etage 4 : chemin ====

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
    return run_alternatives(p.terrain.dem, cost, p.start_rc, p.end_rc, p.resolution, n_alternatives)


def _finer(window, origin, size, ratio):
    """Fenetre d'une grille grossiere -> (fenetre fine, indice grossier de chaque cellule fine)."""
    a = int((window.start - origin) * ratio)
    b = min(math.ceil((window.stop - origin) * ratio), size)
    idx = ((np.arange(a, b) + 0.5) / ratio).astype(int) + origin - window.start
    return slice(a, b), np.clip(idx, 0, window.stop - window.start - 1)


# la grille grossiere reste en memoire pendant la passe fine : MNT, sentiers, masques
COARSE_BYTES_PER_PX = 12


def _refine(ctx, coarse, paths, start, end):
    """Refait chaque trace a maille fine dans un couloir autour du trace grossier.
    -> (RasterPass, chemins), None si la maille fine ne tient pas ou n'apporte rien.
    Leve RouteNotFoundError si les murs vus de pres ferment tous les couloirs."""
    if coarse.terrain.dem_res > coarse.resolution:
        return None     # relief source plus grossier que la grille, rien a gagner
    shape = coarse.terrain.dem.shape
    for buffer_m in CORRIDOR_BUFFERS_M:
        lanes = [corridor(c, shape, int(buffer_m / coarse.resolution)) for c, _, _ in paths]
        r0, c0 = (min(w[i].start for w, _ in lanes) for i in (0, 1))
        r1, c1 = (max(w[i].stop for w, _ in lanes) for i in (0, 1))
        # cale sur 10 m : 5 m n'est pas un multiple de 2 m
        r0, c0 = r0 // 2 * 2, c0 // 2 * 2
        r1, c1 = min(-(-r1 // 2) * 2, shape[0]), min(-(-c1 // 2) * 2, shape[1])
        bboxes = window_bboxes(np.s_[r0:r1, c0:c1], coarse.terrain.transform)
        res = fine_resolution(bboxes["bbox_l93"], held_mb=COARSE_BYTES_PER_PX * shape[0] * shape[1] / 1e6)
        if res is None:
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
            out.append((c + off, cost, dt))
        # tout le monde passe, ou dernier essai : on garde ce qui passe
        if len(out) == len(paths) or (out and buffer_m == CORRIDOR_BUFFERS_M[-1]):
            return fine, sorted(out, key=lambda x: x[1])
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


# ==== etage 5 : assemblage ====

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
    props["steep_passages"] = steep_passages(path, terrain.slope, STEEP_DEG, res, terrain.on_trail)
    if not ctx.free:
        return
    beyond = [x for x in steep_passages(path, terrain.slope, slope_limits(ctx.profile)[0], res, terrain.on_trail)
              if not x["on_trail"]]
    found = {"slope": sum(x["length_m"] for x in beyond) / 1000}
    if terrain.glacier_mask is not None and not getattr(ctx.profile, "glacier", False):
        found["glacier"] = props["distance_km"] * props["glacier_pct"] / 100
    if ctx.max_diff is not None and ctx.max_diff < MAX_GRADE:
        found["grade"] = check.hard_trail_km(feature, ctx.max_diff)
    if terrain.ferrata is not None:
        on = terrain.ferrata[path[1:, 0], path[1:, 1]]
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


def _flag_alternatives(ctx, features):
    reasons = sorted({v["reason"] for f in features for v in f["properties"]["out_of_profile"]})
    ctx.warnings.append({"code": "out_of_profile_alternative",
                         "message": "Alternative hors profil : " + _reasons_text(reasons) + ".", "reasons": reasons})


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


def _control(ctx, result):
    """Dernier mot avant l'affichage : ce qui sort du profil n'est jamais l'itineraire principal."""
    routes = result.get("routes") or [result["route"]]
    clear = check.around([ctx.start, ctx.end])
    forbidden = _forbidden(ctx)
    known = [check.control(f, ctx.profile, clear, forbidden) for f in routes]
    try:
        for f in routes:
            check.off_trail_limits(f, ctx.profile, ctx.coarse_outside)
    except Exception as e:
        logger.warning("controle des espaces proteges impossible: %s", e)
        ctx.degrade("protected")
    if not all(known) and not any(w["code"] == "profile_check_incomplete" and "glacier" in w["reasons"]
                                  for w in ctx.warnings):
        ctx.degrade("glacier")
    good = [f for f in routes if not f["properties"].get("out_of_profile")]
    bad = [f for f in routes if f["properties"].get("out_of_profile")]
    if result.get("route") is not None and bad:
        ctx.warnings = [w for w in ctx.warnings if w["code"] != "out_of_profile_alternative"]
        if good:
            _flag_alternatives(ctx, bad)
        else:
            reasons = [v["reason"] for v in bad[0]["properties"]["out_of_profile"]]
            ctx.fallback(result.get("strategy"), "out_of_profile", "control")
            ctx.warnings.append({"code": "no_route_in_profile", "reasons": reasons,
                                 "message": "Aucun itinéraire dans votre profil. Itinéraire hors profil : "
                                            + _reasons_text(reasons) + "."})
            result.update(status="out_of_profile")
        routes = good + bad
        for i, f in enumerate(routes):
            f["properties"].update(route_index=i, is_optimal=bool(good) and i == 0)
        result.update(route=good[0] if good else None, routes=routes, n_routes=len(routes))
    if result["status"] == "out_of_profile":
        # motifs relus apres le controle : une zone ou un glacier a pu s'y ajouter
        reasons = [v["reason"] for v in routes[0]["properties"].get("out_of_profile") or []]
        for w in ctx.warnings:
            if w["code"] == "no_route_in_profile" and reasons:
                w["message"] = w["message"].split(" : ")[0] + " : " + _reasons_text(reasons) + "."
                w["reasons"] = reasons
    return result


# --- avertissements propres a un trace ---

_ZONE_TEXT = {"crevasse": "crevasse", "serac": "sérac", "cornice": "corniche", "rockfall": "chute de pierres"}
_MONTHS = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
           "novembre", "décembre")


def _steep_text(ctx, feature):
    found = feature["properties"].get("steep_passages")
    if not found:
        return None
    lengths = [x["length_m"] for x in found]
    return (f"Pente de plus de {STEEP_DEG}° : {sum(lengths)} m au total, {max(lengths)} m d'affilée, "
            f"{max(x['max_deg'] for x in found)}° au plus raide.")


def _ungraded_text(ctx, feature):
    km = feature["properties"].get("ungraded_km") or 0
    if km < UNGRADED_WARN_KM:
        return None
    steep = 0
    if (ctx.max_diff or MAX_GRADE) <= 2 and getattr(ctx.profile, "activity", "hiking") == "hiking":
        steep = check.ungraded_steep_m(feature)
    return f"{_fr(km)} km sans cotation connue" + (
        f", dont {steep:.0f} m sur un versant de plus de {UNGRADED_STEEP_DEG}°." if steep else ".")


def _zones_text(ctx, feature):
    """Zones de danger traversees ; une zone interdite passe par les motifs hors profil."""
    found = []
    for z in _user_zones(ctx):
        m = 0 if is_forbidden(z) else check.crossed_m(feature, zone_area([z]))
        if m >= 1:
            kind = _ZONE_TEXT.get(z["zone_type"])
            found.append(f"{z['name']}{f' ({kind})' if kind else ''} sur {m:.0f} m")
    return "Passe dans vos zones : " + " ; ".join(found) + "." if found else None


def _snow_text(ctx, feature):
    z = [c[2] for c in feature["geometry"]["coordinates"] if len(c) > 2 and c[2] is not None]
    month = ctx.req.month
    limit = SNOW_POSSIBLE_ABOVE_M[month]
    if not z or max(z) < limit:
        return None
    return f"Terrain supposé sans neige : en {_MONTHS[month - 1]}, il peut y en avoir dès {limit} m."


def _glacier_text(ctx, feature):
    km, years = feature["properties"].get("glacier_km"), feature["properties"].get("glacier_years")
    if not km:
        return None
    when = "sans date" if not years else f"de {years[0]}" if years[0] == years[1] else f"de {years[0]} à {years[1]}"
    return f"Glacier sur {_fr(km)} km, contours {when}. Crevasses non connues."


def _flat_text(ctx, feature):
    km = feature["properties"].get("flat_km")
    return f"Altitude inconnue sur {_fr(km)} km : durée et dénivelé sous-estimés." if km else None


def _coarse_text(ctx, feature):
    km = feature["properties"].get("coarse_km")
    if not km:
        return None
    off = feature["properties"].get("unverified_km")
    return f"Relief à 30 m sur {_fr(km)} km, moins précis" + (
        f", dont {1000 * off:.0f} m hors sentier à la pente non vérifiée." if off else ".")


def _protected_text(ctx, feature):
    found = []
    for a in feature["properties"].get("protected_areas") or []:
        rule = ("sentiers demandés par le gestionnaire" if a["rule"] == "advice" else
                "hors sentier réservé à l'alpinisme")
        found.append(f"{a['name']} sur {1000 * a['km']:.0f} m, {rule} ({a['act']})")
    return "Hors sentier en espace protégé : " + " ; ".join(found) + "." if found else None


_ROUTE_WARNINGS = (("coarse_relief", _coarse_text), ("protected_area", _protected_text), ("elevation_unknown", _flat_text), ("glacier", _glacier_text), ("steep_passages", _steep_text), ("ungraded_trail", _ungraded_text), ("user_zone", _zones_text),
                   ("snow_possible", _snow_text))


def _route_warnings(ctx, result):
    """Chaque itineraire porte les siens (l'export en a besoin), la reponse montre ceux du premier."""
    routes = [f for f in result.get("routes") or [result.get("route")] if f]
    for f in routes:
        found = [(code, text(ctx, f)) for code, text in _ROUTE_WARNINGS]
        f["properties"]["warnings"] = [{"code": c, "message": m} for c, m in found if m]
    if routes:
        ctx.warnings.extend(routes[0]["properties"]["warnings"])


def _summarize(ctx, result):
    """Denivele, duree et soleil de chaque itineraire, meme calcul quelle que soit la branche."""
    routes = result.get("routes") or [result.get("route")]
    try:
        summarize(routes, ctx.req.month, getattr(ctx.profile, "activity", "hiking"), ctx.req.acclimatized)
    except Exception as e:
        logger.warning("resume de l'itineraire incomplet: %s", e, exc_info=True)
        ctx.degrade("summary")


# ==== etage 6 : sauvegarde ====

def persist(ctx, result):
    """Etage 6 : enregistre l'itineraire principal ; un echec devient un avertissement."""
    req = ctx.req
    route = result.get("route")
    if not req.save or result.get("status") != "ok" or not route:
        return
    props = route["properties"]
    route_data = {
        "name": req.name,
        "start_lat": req.start_lat, "start_lon": req.start_lon,
        "end_lat": req.end_lat, "end_lon": req.end_lon,
        "resolution": ctx.resolution or FINE_RESOLUTIONS[0], "month": req.month,
        "acclimatized": req.acclimatized,
        "distance_m": props["distance_km"] * 1000,
        "dplus_m": props["dplus_m"], "dminus_m": props["dminus_m"],
        "time_tobler_h": props["time_tobler_h"],
        "glacier_pct": props.get("glacier_pct", 0),
        "cost_total": props.get("cost_total"),
        "computation_time_s": result.get("computation_time_s", 0),
        "geojson": json.dumps(route),
        "warnings": ctx.warnings,
    }
    try:
        result["saved_route_id"] = save_route(DB_PATH, route_data)
    except (sqlite3.Error, OSError) as e:
        # save fail = pas bloquant, mais on le dit
        logger.warning("auto-save failed: %s", e)
        ctx.warnings.append({"code": "save_failed",
                             "message": "Itinéraire calculé mais non enregistré."})


# ==== enchainement ====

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
        return p, paths
    except RouteNotFoundError:
        # un passage etroit se perd a 5 m : derniere chance, toute la zone a maille fine
        # deja tente avec le terrain verifie : le refaire rouvert doublait l'attente pour une alternative
        again = ctx.opened and not ctx.free
        res = fine_resolution(bboxes["bbox_l93"]) if two_passes and not again else None
        if res is None:
            raise
        logger.info("rien a %g m, zone entiere a %g m", resolution, res)
        p = raster_pass(ctx, bboxes, res, start, end)
        return p, find_path(p, n_alt)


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
    result = _run_pipeline(req, progress_callback, layers_out, keep_origins)
    # garde-fou : jamais de status ok avec une route vide
    if result.get("status") == "ok" and not _route_is_usable(result.get("route")):
        raise RouteNotFoundError("route vide ou nulle en sortie du pipeline")
    return result
