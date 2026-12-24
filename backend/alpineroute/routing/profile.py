# profil du marcheur -> routage reseau qui reste dans ses capacites
# cotation max (T1-T6 = sac_scale osm), glacier oui/non, escalade oui/non (via ferrata)
# le raster hors sentier n'est PAS contraint ici (masques par profil plus tard)

import os
import json
import logging

import httpx

from alpineroute.config import (
    VALHALLA_BASE_URL, VALHALLA_TIMEOUT_S, SNAP_MAX_DISTANCE_M,
    PROFILE_MAX_EXCLUDE_LOCATIONS, PROFILE_MAX_REROUTES,
    VIA_FERRATA_IDS_PATH,
)
from alpineroute.dem.edition import file_path
from alpineroute.http_client import HEADERS
from alpineroute.utils import DataNotFoundError

log = logging.getLogger(__name__)

MAX_GRADE = 6  # T6 = sac_scale difficult_alpine_hiking


def _get(profile, key, default=None):
    if profile is None:
        return default
    if isinstance(profile, dict):
        return profile.get(key, default)
    return getattr(profile, key, default)


def max_difficulty(profile):
    """Cotation max du profil -> max_hiking_difficulty Valhalla (meme echelle)."""
    from alpineroute.config import VALHALLA_MAX_HIKING_DIFFICULTY
    g = _get(profile, "max_grade", VALHALLA_MAX_HIKING_DIFFICULTY)
    return max(1, min(MAX_GRADE, int(g)))


# --- attributs par troncon ---

def trace_edges(coords):
    """sac_scale + way_id par troncon d'une forme deja routee (lat, lon).
    Retourne [{from_idx, to_idx, sac_scale, way_id, length_km}] ou None si echec."""
    if not coords or len(coords) < 2:
        return None
    payload = {
        "shape": [{"lat": la, "lon": lo} for la, lo in coords],
        "costing": "pedestrian",
        # T6 ici : on decrit la forme, on ne la refuse pas
        "costing_options": {"pedestrian": {"max_hiking_difficulty": MAX_GRADE}},
        "shape_match": "edge_walk",
        "units": "kilometers",
        "filters": {
            "attributes": ["edge.sac_scale", "edge.way_id", "edge.length",
                           "edge.begin_shape_index", "edge.end_shape_index"],
            "action": "include",
        },
    }
    try:
        r = httpx.post(f"{VALHALLA_BASE_URL}/trace_attributes", json=payload,
                       headers=HEADERS, timeout=VALHALLA_TIMEOUT_S)
        if r.status_code != 200:
            log.warning("trace_attributes HTTP %d: %s", r.status_code, r.text[:200])
            return None
        edges = r.json().get("edges", [])
    except Exception as e:
        log.warning("trace_attributes echec: %s", e)
        return None
    out = []
    for e in edges:
        out.append({
            "from_idx": e.get("begin_shape_index", 0),
            "to_idx": e.get("end_shape_index", 0),
            "sac_scale": int(e.get("sac_scale", 0) or 0),
            "way_id": e.get("way_id"),
            "length_km": float(e.get("length", 0) or 0),
        })
    return out


def _cum_km(coords):
    from alpineroute.routing.network import haversine_km
    cum = [0.0]
    for (la1, lo1), (la2, lo2) in zip(coords[:-1], coords[1:]):
        cum.append(cum[-1] + haversine_km(la1, lo1, la2, lo2))
    return cum


def sac_scale_segments(edges, coords, offset_km=0.0):
    """Troncons -> [{from_km, to_km, sac_scale}], km le long de la forme (lat, lon).
    En km : survit au sous-echantillonnage et a l'assemblage. Contigus de meme cotation fusionnes."""
    if not edges or not coords:
        return []
    cum = _cum_km(coords)
    n = len(cum)
    segs = []
    for e in edges:
        a = offset_km + cum[min(max(e["from_idx"], 0), n - 1)]
        b = offset_km + cum[min(max(e["to_idx"], 0), n - 1)]
        if b <= a:
            continue
        if segs and segs[-1]["sac_scale"] == e["sac_scale"] and abs(segs[-1]["to_km"] - a) < 1e-3:
            segs[-1]["to_km"] = round(b, 3)
        else:
            segs.append({"from_km": round(a, 3), "to_km": round(b, 3),
                         "sac_scale": e["sac_scale"]})
    return segs


# --- donnees de controle ---

_vf_cache = {"key": None, "ids": None}


def via_ferrata_way_ids():
    """ids OSM des via ferrata, tires du meme PBF que les tuiles du moteur.
    Leve si la liste manque (controle alors marque non fait)."""
    try:
        path = file_path("osm/via_ferrata_ids.json")
    except DataNotFoundError:
        path = VIA_FERRATA_IDS_PATH   # pas d'edition : liste locale
    key = (path, os.path.getmtime(path))
    if _vf_cache["key"] != key:
        with open(path, encoding="utf-8") as f:
            _vf_cache["ids"] = set(json.load(f)["way_ids"])
        _vf_cache["key"] = key
    return _vf_cache["ids"]


def glacier_polygons(bbox_l93):
    """Contours RGI de l'emprise (GeoDataFrame L93), ou leve si RGI absent."""
    from alpineroute.cost.glacier import find_rgi_shapefiles, load_and_clip_rgi
    shp = find_rgi_shapefiles()
    if not shp:
        raise DataNotFoundError("pas de shapefiles RGI")
    return load_and_clip_rgi(shp[0], bbox_l93)


# --- classement ---

def violations(coords, edges, profile, vf_ids=None, glaciers=None):
    """Troncons hors profil. Retourne [{idx, reason, km, mid}] (mid = (lat, lon))."""
    from alpineroute.utils import wgs84_to_l93
    from shapely.geometry import Point

    grade = max_difficulty(profile)
    allow_glacier = bool(_get(profile, "glacier", False))
    allow_climb = bool(_get(profile, "climbing", False))
    glacier_union = None
    if glaciers is not None and len(glaciers) > 0 and not allow_glacier:
        glacier_union = glaciers.geometry.union_all() if hasattr(glaciers.geometry, "union_all") \
            else glaciers.geometry.unary_union

    out = []
    n = len(coords)
    for i, e in enumerate(edges or []):
        a = min(max(e["from_idx"], 0), n - 1)
        b = min(max(e["to_idx"], 0), n - 1)
        mid = coords[(a + b) // 2]
        reasons = []
        if e["sac_scale"] > grade:
            reasons.append("grade")
        if not allow_climb and vf_ids and e.get("way_id") in vf_ids:
            reasons.append("via_ferrata")
        if glacier_union is not None:
            x, y = wgs84_to_l93(mid[1], mid[0])
            if glacier_union.contains(Point(x, y)):
                reasons.append("glacier")
        for r in reasons:
            out.append({"idx": i, "reason": r, "km": e["length_km"], "mid": mid})
    return out


def summarize(viol):
    """[{reason, km}] par motif, km arrondis."""
    acc = {}
    for v in viol:
        acc[v["reason"]] = acc.get(v["reason"], 0.0) + v["km"]
    return [{"reason": k, "km": round(km, 2)} for k, km in sorted(acc.items())]


def route_with_profile(start, end, profile, route_fn, checks):
    """Itineraire reseau dans le profil + itineraire libre s'il en sort.
    route_fn(start, end, max_difficulty=, exclude_locations=) -> vr (avec "edges") ou None
    checks(coords) -> (vf_ids ou None, glaciers ou None) ; None = controle impossible
    Retourne {route, free, free_viol, unchecked}."""
    unchecked = set()

    def _route(max_difficulty, exclude_locations=None):
        vr = route_fn(start, end, max_difficulty=max_difficulty, exclude_locations=exclude_locations)
        # plafond bas -> valhalla accroche parfois un bout de sentier loin des points demandes
        # (P09 : 66 m au lieu de 1,6 km) : ce n'est pas un itineraire
        if vr is not None and (vr.get("snap_start_m", 0) > SNAP_MAX_DISTANCE_M
                               or vr.get("snap_end_m", 0) > SNAP_MAX_DISTANCE_M):
            log.info("profil: accroche trop loin (%.0f / %.0f m), ignore",
                     vr.get("snap_start_m", 0), vr.get("snap_end_m", 0))
            return None
        return vr

    def _check(vr):
        if vr.get("edges") is None:
            # sans troncons (trace_attributes en panne) : rien a classer, seul le plafond valhalla joue
            unchecked.add("grade")
            if not _get(profile, "climbing", False):
                unchecked.add("via_ferrata")
            if not _get(profile, "glacier", False):
                unchecked.add("glacier")
            return []
        vf, gl = checks(vr["coords"])
        if vf is None and not _get(profile, "climbing", False):
            unchecked.add("via_ferrata")
        if gl is None and not _get(profile, "glacier", False):
            unchecked.add("glacier")
        return violations(vr["coords"], vr.get("edges"), profile, vf, gl)

    free = _route(MAX_GRADE)
    free_viol = _check(free) if free is not None else []

    # libre controle et sans troncon hors profil -> c'est le meilleur dans le profil
    if free is not None and not free_viol and free.get("edges") is not None:
        return {"route": free, "free": None, "free_viol": [], "unchecked": sorted(unchecked)}

    excl = []
    grade = max_difficulty(profile)
    vr = _route(grade)
    for _ in range(PROFILE_MAX_REROUTES):
        if vr is None:
            break
        viol = _check(vr)
        if not viol:
            break
        # on exclut les troncons fautifs et on recalcule
        for v in viol:
            pt = {"lat": v["mid"][0], "lon": v["mid"][1]}
            if pt not in excl:
                excl.append(pt)
        excl = excl[:PROFILE_MAX_EXCLUDE_LOCATIONS]
        vr = _route(grade, excl)
    else:
        # encore hors profil apres les tours : pas d'itineraire principal
        if vr is not None and _check(vr):
            log.info("profil: toujours hors profil apres %d exclusions", len(excl))
            vr = None

    if not free_viol:
        free = None
    return {"route": vr, "free": free, "free_viol": free_viol, "unchecked": sorted(unchecked)}
