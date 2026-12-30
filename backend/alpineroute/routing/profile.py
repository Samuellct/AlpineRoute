# profil du marcheur -> routage reseau qui reste dans ses capacites
# cotation max (T1-T6 = sac_scale osm), glacier oui/non, escalade oui/non (via ferrata)
# hors sentier : glacier (stages/surface.py) et pente (cost/steep.py)

import os
import json
import logging

import numpy as np
import shapely

from alpineroute.config import (
    GLACIER_TOUCH_M, SNAP_MAX_DISTANCE_M,
    PROFILE_MAX_EXCLUDE_LOCATIONS, PROFILE_MAX_REROUTES,
    VIA_FERRATA_IDS_PATH,
)
from alpineroute.dem.edition import file_path
from alpineroute.routing import valhalla_client
from alpineroute.utils import DataNotFoundError, haversine_km

log = logging.getLogger(__name__)

MAX_GRADE = 6  # T6 = sac_scale difficult_alpine_hiking
TRACE_PIECES = 10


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

def _trace(coords, match):
    """Un appel trace_attributes. -> (troncons ou None, faut-il insister autrement ?)"""
    payload = {
        "shape": [{"lat": la, "lon": lo} for la, lo in coords],
        "costing": "pedestrian",
        # T6 ici : on decrit la forme, on ne la refuse pas
        "costing_options": {"pedestrian": {"max_hiking_difficulty": MAX_GRADE}},
        "shape_match": match,
        "units": "kilometers",
        "filters": {
            "attributes": ["edge.sac_scale", "edge.way_id", "edge.length", "edge.use",
                           "edge.begin_shape_index", "edge.end_shape_index", "shape"],
            "action": "include",
        },
    }
    try:
        r = valhalla_client.post("/trace_attributes", payload)
        if r.status_code != 200:
            log.warning("trace_attributes %s HTTP %d: %s", match, r.status_code, r.text[:200])
            return None, r.status_code == 400
        data = r.json()
        edges = data.get("edges", [])
        at = _same_shape(coords, data.get("shape"), sum(e.get("length", 0) for e in edges)) if match != "edge_walk" else None
    except Exception as e:
        log.warning("trace_attributes echec: %s", e)
        return None, False
    if at is not None and not len(at):
        return None, True       # appariement parti ailleurs
    out = []
    for e in edges:
        out.append({
            "from_idx": e.get("begin_shape_index", 0) if at is None else int(at[e["begin_shape_index"]]),
            "to_idx": e.get("end_shape_index", 0) if at is None else int(at[e["end_shape_index"]]),
            "sac_scale": int(e.get("sac_scale", 0) or 0),
            "way_id": e.get("way_id"),
            "length_km": float(e.get("length", 0) or 0),
            "use": e.get("use"),
        })
    return out, True


def _same_shape(coords, shape, edges_km):
    """Forme rendue par l'appariement -> indice dans coords de chacun de ses points ; vide si ce n'est plus le meme trace."""
    from alpineroute.routing.network import decode_valhalla_shape
    want, got = np.array(_cum_km(coords)), np.array(_cum_km(decode_valhalla_shape(shape)))
    if abs(edges_km - want[-1]) > max(0.02 * want[-1], 0.03) or abs(got[-1] - want[-1]) > max(0.02 * want[-1], 0.03):
        return np.array([], int)
    if len(got) == len(want):
        return np.arange(len(want))
    return np.abs(want[None] - got[:, None] * want[-1] / max(got[-1], 1e-9)).argmin(axis=1)


def _pieces(coords, n=TRACE_PIECES):
    """Forme coupee en morceaux de sommets, sans attribut. Un morceau en echec ne fait pas tomber les autres."""
    cum = _cum_km(coords)
    cuts = np.unique(np.linspace(0, len(coords) - 1, n + 1).astype(int))
    return [{"from_idx": int(a), "to_idx": int(b), "sac_scale": None, "way_id": None, "length_km": cum[b] - cum[a],
             "use": None} for a, b in zip(cuts[:-1], cuts[1:])]


def trace_edges(coords):
    """sac_scale, way_id et usage par troncon d'une forme deja routee (lat, lon).
    -> [{from_idx, to_idx, sac_scale, way_id, length_km, use}], sac_scale None la ou rien n'a pu etre lu ; None si echec."""
    if not coords or len(coords) < 2:
        return None
    for match in ("edge_walk", "walk_or_snap"):
        edges, retry = _trace(coords, match)
        if edges is not None or not retry:
            return edges
    out = []
    for p in _pieces(coords):
        a = p["from_idx"]
        edges, retry = _trace(coords[a:p["to_idx"] + 1], "walk_or_snap")
        if not retry:
            return None     # moteur injoignable
        out += [p] if edges is None else [{**e, "from_idx": e["from_idx"] + a, "to_idx": e["to_idx"] + a} for e in edges]
    return out if any(e["sac_scale"] is not None for e in out) else None


def _cum_km(coords):
    cum = [0.0]
    for (la1, lo1), (la2, lo2) in zip(coords[:-1], coords[1:]):
        cum.append(cum[-1] + haversine_km(la1, lo1, la2, lo2))
    return cum


def sac_scale_segments(edges, coords, offset_km=0.0):
    """Troncons -> [{from_km, to_km, sac_scale}], km le long de la forme (lat, lon).
    ungraded : sentier sans cotation dans OSM (une route ou une piste n'en a pas besoin).
    En km : survit au sous-echantillonnage et a l'assemblage. Contigus de meme cotation fusionnes."""
    if not edges or not coords:
        return []
    cum = _cum_km(coords)
    n = len(cum)
    segs = []
    for e in edges:
        a = offset_km + cum[min(max(e["from_idx"], 0), n - 1)]
        b = offset_km + cum[min(max(e["to_idx"], 0), n - 1)]
        if b <= a or e["sac_scale"] is None:
            continue
        kind = {"sac_scale": e["sac_scale"]}
        if e["sac_scale"] == 0 and e.get("use") == "path":
            kind["ungraded"] = True
        if segs and {k: v for k, v in segs[-1].items() if not k.endswith("_km")} == kind and abs(segs[-1]["to_km"] - a) < 1e-3:
            segs[-1]["to_km"] = round(b, 3)
        else:
            segs.append({"from_km": round(a, 3), "to_km": round(b, 3), **kind})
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


# --- classement ---

def violations(coords, edges, profile, vf_ids=None, glaciers=None, clear=None, forbidden=None):
    """Troncons hors profil. Retourne [{idx, reason, km, mid}] (mid = (lat, lon)), km = part fautive.
    clear : abords du depart et de l'arrivee, ou le glacier n'est pas compte.
    forbidden : zones interdites de l'utilisateur (L93)."""
    from alpineroute.utils import wgs84_to_l93

    grade = max_difficulty(profile)
    allow_glacier = bool(_get(profile, "glacier", False))
    allow_climb = bool(_get(profile, "climbing", False))
    area = None
    if glaciers is not None and len(glaciers) > 0 and not allow_glacier:
        area = shapely.union_all(glaciers.geometry.values)
        if clear is not None:
            area = area.difference(clear)
        shapely.prepare(area)
    if forbidden is not None:
        shapely.prepare(forbidden)
    if area is not None or forbidden is not None:
        c = np.array(coords, float)
        xy = np.c_[wgs84_to_l93(c[:, 1], c[:, 0])]

    out = []
    n = len(coords)
    for i, e in enumerate(edges or []):
        a = min(max(e["from_idx"], 0), n - 1)
        b = min(max(e["to_idx"], 0), n - 1)
        reasons = {}
        if (e["sac_scale"] or 0) > grade:
            reasons["grade"] = e["length_km"]
        if not allow_climb and vf_ids and e.get("way_id") in vf_ids:
            reasons["via_ferrata"] = e["length_km"]
        for reason, zone in (("glacier", area), ("zone", forbidden)):
            if zone is not None and b > a:
                line = shapely.linestrings(xy[a:b + 1])
                if zone.intersects(line):
                    reasons[reason] = zone.intersection(line).length / 1000
        out += [{"idx": i, "reason": r, "km": km, "mid": coords[(a + b) // 2]} for r, km in reasons.items()]
    if 1000 * sum(v["km"] for v in out if v["reason"] == "glacier") <= GLACIER_TOUCH_M:
        out = [v for v in out if v["reason"] != "glacier"]
    return out


def summarize(viol):
    """[{reason, km}] par motif, km arrondis."""
    acc = {}
    for v in viol:
        acc[v["reason"]] = acc.get(v["reason"], 0.0) + v["km"]
    return [{"reason": k, "km": max(round(km, 2), 0.01)} for k, km in sorted(acc.items())]


def unchecked_km(edges):
    """Km dont ni la cotation ni la via ferrata n'ont pu etre lues."""
    return sum(e["length_km"] for e in edges or [] if e["sac_scale"] is None)


def route_with_profile(start, end, profile, route_fn, checks, clear=None, forbidden=None, with_free=True):
    """Itineraire reseau dans le profil + itineraire libre s'il en sort.
    route_fn(start, end, max_difficulty=, exclude_locations=) -> vr (avec "edges") ou None ;
        exclude_locations None = itineraire libre, liste = dans le profil
    checks(coords) -> (vf_ids ou None, glaciers ou None) ; None = controle impossible
    with_free : cherche aussi l'itineraire libre ; faux pour un candidat de plus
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
        edges = vr.get("edges")
        if edges is None or unchecked_km(edges):
            unchecked.add("grade")
            if not _get(profile, "climbing", False):
                unchecked.add("via_ferrata")
        vf, gl = checks(vr["coords"])
        if vf is None and not _get(profile, "climbing", False):
            unchecked.add("via_ferrata")
        if gl is None and not _get(profile, "glacier", False):
            unchecked.add("glacier")
        # sans troncons (trace_attributes en panne), le glacier se lit quand meme sur la forme
        return violations(vr["coords"], _pieces(vr["coords"], n=50) if edges is None else edges, profile, vf, gl, clear,
                          forbidden)

    free = _route(MAX_GRADE) if with_free else None
    free_viol = _check(free) if free is not None else []

    # libre controle et sans troncon hors profil -> c'est le meilleur dans le profil
    if free is not None and not free_viol and free.get("edges") is not None:
        return {"route": free, "free": None, "free_viol": [], "unchecked": sorted(unchecked)}

    excl = []
    grade = max_difficulty(profile)
    vr = _route(grade, excl)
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
