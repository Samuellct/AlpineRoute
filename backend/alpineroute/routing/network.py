# client Valhalla -- routage reseau OSM pieton
# utilise pour le mode hybride (sentiers OSM + hors-piste raster)

import json
import math
import httpx
import numpy as np

from alpineroute.config import (
    VALHALLA_TIMEOUT_S,
    VALHALLA_MAX_HIKING_DIFFICULTY,
    VALHALLA_ELEVATION_INTERVAL_M,
    VALHALLA_DETOUR_THRESHOLD,
    VALHALLA_MIN_DIRECT_M,
)
from alpineroute.dem.edition import component, file_path
from alpineroute.utils import ValhallaError, setup_logging
from alpineroute.routing import valhalla_client
from alpineroute.routing.profile import trace_edges

log = setup_logging(__name__)


def decode_valhalla_shape(encoded):
    """Decode une polyline Google encodee precision 6 (specifique Valhalla).
    Retourne list de (lat, lon)."""
    coords = []
    i = 0
    lat = 0
    lng = 0
    while i < len(encoded):
        # lat
        shift = 0
        result = 0
        while True:
            b = ord(encoded[i]) - 63
            i += 1
            result |= (b & 0x1F) << shift
            shift += 5
            if b < 0x20:
                break
        lat += (~(result >> 1) if (result & 1) else (result >> 1))

        # lng
        shift = 0
        result = 0
        while True:
            b = ord(encoded[i]) - 63
            i += 1
            result |= (b & 0x1F) << shift
            shift += 5
            if b < 0x20:
                break
        lng += (~(result >> 1) if (result & 1) else (result >> 1))

        coords.append((lat / 1e6, lng / 1e6))

    return coords


def valhalla_available():
    """Check si Valhalla repond. Retourne True/False, jamais d'exception."""
    return valhalla_client.available()


def data_mismatch():
    """Sentiers de l'edition, tuiles du moteur et liste des via ferrata tires du meme extrait OSM ?
    -> ce qui differe, liste vide si tout va ensemble ou si rien ne permet de le dire"""
    out = []
    net, osm = component("network"), component("osm")
    if net is None:
        return out
    tiles = valhalla_client.tiles_date()
    if tiles is not None and tiles != net["tileset_last_modified"]:
        out.append("tiles")
    if osm and osm["source_pbf"] != net["source_pbf"]:
        out.append("trails")
    try:
        with open(file_path("osm/via_ferrata_ids.json"), encoding="utf-8") as f:
            if json.load(f).get("source_pbf") != net["source_pbf"]:
                out.append("via_ferrata")
    except (OSError, ValueError):
        out.append("via_ferrata")
    return out


def valhalla_locate(point_wgs84, max_difficulty=None, radius_m=None):
    """Snap un point WGS84 (lat, lon) sur le reseau Valhalla.
    radius_m : tous les troncons a cette distance, sinon le plus proche seulement.
    Retourne le JSON brut ou None si echec."""
    if max_difficulty is None:
        max_difficulty = VALHALLA_MAX_HIKING_DIFFICULTY

    lat, lon = point_wgs84
    payload = {
        "locations": [{"lat": lat, "lon": lon}],
        "costing": "pedestrian",
        "costing_options": {
            "pedestrian": {"max_hiking_difficulty": max_difficulty}
        },
    }
    if radius_m is not None:
        payload["locations"][0]["radius"] = int(radius_m)
    try:
        r = valhalla_client.post("/locate", payload)
        if r.status_code == 200:
            return r.json()
        log.warning("locate %s -> HTTP %d", point_wgs84, r.status_code)
        return None
    except (httpx.HTTPError, OSError, ValueError) as e:
        log.warning("locate %s echec: %s", point_wgs84, e)
        return None


def valhalla_matrix(sources, targets, max_difficulty):
    """Durees Valhalla (s) entre deux listes de (lat, lon). -> tableau, inf sans chemin ; None si echec."""
    payload = {
        "sources": [{"lat": lat, "lon": lon} for lat, lon in sources],
        "targets": [{"lat": lat, "lon": lon} for lat, lon in targets],
        "costing": "pedestrian",
        "costing_options": {"pedestrian": {"max_hiking_difficulty": max_difficulty}},
    }
    try:
        r = valhalla_client.post("/sources_to_targets", payload)
        if r.status_code != 200:
            log.warning("matrice -> HTTP %d: %s", r.status_code, r.text[:200])
            return None
        rows = r.json()["sources_to_targets"]
        return np.array([[np.inf if x.get("time") is None else x["time"] for x in row] for row in rows], float)
    except (httpx.HTTPError, OSError, ValueError, KeyError) as e:
        log.warning("matrice echec: %s", e)
        return None


# 170 : reseaux separes, 171 : pas de troncon a proximite, 442 : pas de chemin
NO_ROUTE_CODES = (170, 171, 442)


def _error_code(r):
    try:
        return int(r.json()["error_code"])
    except (KeyError, TypeError, ValueError):
        return None


def valhalla_route(start_wgs84, end_wgs84, max_difficulty=None, exclude_locations=None,
                   with_edges=True, exclude_polygons=None):
    """Calcule une route pieton Valhalla entre deux points WGS84 (lat, lon).
    Retourne dict {coords, distance_km, duration_s, shape_encoded} ou None si pas de route.
    Raise ValhallaError sur erreur reseau/serveur."""
    if max_difficulty is None:
        max_difficulty = VALHALLA_MAX_HIKING_DIFFICULTY

    lat1, lon1 = start_wgs84
    lat2, lon2 = end_wgs84
    payload = {
        "locations": [
            {"lat": lat1, "lon": lon1},
            {"lat": lat2, "lon": lon2},
        ],
        "costing": "pedestrian",
        "costing_options": {
            "pedestrian": {"max_hiking_difficulty": max_difficulty}
        },
        "units": "kilometers",
        "elevation_interval": VALHALLA_ELEVATION_INTERVAL_M,
    }
    if exclude_locations:
        payload["exclude_locations"] = exclude_locations
    if exclude_polygons:
        payload["exclude_polygons"] = exclude_polygons

    try:
        r = valhalla_client.post("/route", payload)
    except httpx.TimeoutException:
        raise ValhallaError(f"Valhalla timeout ({VALHALLA_TIMEOUT_S}s)")
    except httpx.HTTPError as e:
        raise ValhallaError(f"Valhalla HTTP error: {e}")

    # 400 = pas de route trouvee (normal en montagne), ou requete que valhalla refuse
    if r.status_code == 400:
        code = _error_code(r)
        if code is not None and code not in NO_ROUTE_CODES:
            raise ValhallaError(f"requete refusee par Valhalla ({code}): {r.text[:200]}")
        log.info("Pas de route Valhalla %s -> %s", start_wgs84, end_wgs84)
        return None

    if r.status_code != 200:
        raise ValhallaError(f"Valhalla HTTP {r.status_code}: {r.text[:200]}")

    try:
        data = r.json()
        trip = data["trip"]
        leg = trip["legs"][0]
        shape_enc = leg["shape"]
        coords = decode_valhalla_shape(shape_enc)
        summary = trip["summary"]
        elevations = elevations_at_vertices(
            coords, leg.get("elevation"),
            leg.get("elevation_interval", VALHALLA_ELEVATION_INTERVAL_M))

        # parse maneuvers pour detection detours (Phase 7)
        maneuvers = []
        for m in leg.get("maneuvers", []):
            maneuvers.append({
                "begin_shape_index": m.get("begin_shape_index", 0),
                "end_shape_index": m.get("end_shape_index", 0),
                "length_km": m.get("length", 0),
            })

        # distance entre points demandes et points snappes par Valhalla
        snap_start = coords[0] if coords else (lat1, lon1)
        snap_end = coords[-1] if coords else (lat2, lon2)
        snap_start_m = haversine_km(lat1, lon1, snap_start[0], snap_start[1]) * 1000
        snap_end_m = haversine_km(lat2, lon2, snap_end[0], snap_end[1]) * 1000

        return {
            "coords": coords,
            "distance_km": summary["length"],
            "duration_s": summary["time"],
            "shape_encoded": shape_enc,
            "maneuvers": maneuvers,
            "snap_start": snap_start,
            "snap_end": snap_end,
            "snap_start_m": snap_start_m,
            "snap_end_m": snap_end_m,
            "elevations": elevations,
            "elevation_source": "valhalla" if elevations else None,
            # sac_scale + way_id par troncon (None si trace_attributes echoue)
            "edges": trace_edges(coords) if with_edges else None,
        }
    except (KeyError, IndexError) as e:
        raise ValhallaError(f"Reponse Valhalla inattendue: {e}")


def elevations_at_vertices(coords, samples, interval_m):
    """Altitude de chaque sommet (lat, lon) a partir du profil Valhalla
    echantillonne tous les interval_m le long de la route.
    Retourne une liste parallele a coords (None si pas de donnee), ou None."""
    if not samples or not coords:
        return None
    # valhalla met une valeur sentinelle tres negative qd pas de tuile hgt
    vals = [v if v is not None and v > -1000 else None for v in samples]
    cum = [0.0]
    for (la1, lo1), (la2, lo2) in zip(coords[:-1], coords[1:]):
        cum.append(cum[-1] + haversine_km(la1, lo1, la2, lo2) * 1000)
    total = cum[-1]
    n = len(vals)
    if n == 1:
        return [vals[0]] * len(coords)
    pos = [min(i * interval_m, total) for i in range(n)]
    pos[-1] = max(total, pos[-2])  # le dernier echantillon tombe sur l'arrivee

    out = []
    j = 0
    for d in cum:
        while j < n - 2 and pos[j + 1] < d:
            j += 1
        a, b = vals[j], vals[j + 1]
        span = pos[j + 1] - pos[j]
        t = 0.0 if span <= 0 else min(max((d - pos[j]) / span, 0.0), 1.0)
        if a is None or b is None:
            # on prend le voisin connu le plus proche, sinon rien
            near = a if t < 0.5 else b
            out.append(near if near is not None else (a if a is not None else b))
        else:
            out.append(a + (b - a) * t)
    return out


def parse_locate_snap(locate_result):
    """Extrait le point snappe depuis la reponse /locate Valhalla.
    Retourne (lat, lon) ou None."""
    if not locate_result or not isinstance(locate_result, list):
        return None
    loc = locate_result[0]
    if not isinstance(loc, dict):
        return None
    edges = loc.get("edges")
    if not edges:
        return None
    e = edges[0]
    snap_lat = e.get("correlated_lat")
    snap_lon = e.get("correlated_lon")
    if snap_lat is not None and snap_lon is not None:
        return (snap_lat, snap_lon)
    return None


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance en km entre deux points WGS84 (formule haversine)."""
    R = 6371.0
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def is_detour_excessive(vr, start_wgs84, end_wgs84, threshold=VALHALLA_DETOUR_THRESHOLD):
    """True si la route reseau fait un detour absurde par rapport au vol d'oiseau.
    vr : route Valhalla (dict) ou sa distance en km."""
    dist_km = vr["distance_km"] if isinstance(vr, dict) else vr
    direct_km = haversine_km(start_wgs84[0], start_wgs84[1], end_wgs84[0], end_wgs84[1])

    # court trajet -> on laisse passer
    if direct_km < VALHALLA_MIN_DIRECT_M / 1000:
        return False

    ratio = dist_km / direct_km
    if ratio > threshold:
        log.info("detour excessif: %.1f km Valhalla / %.1f km direct = ratio %.1f",
                 dist_km, direct_km, ratio)
        return True
    return False
