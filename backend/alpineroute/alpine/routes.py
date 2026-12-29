# parsing GPX, stats, conversion GeoJSON pour les traces alpine

import os
import json
import math
import logging

import gpxpy
import gpxpy.gpx
import numpy as np
import shapely

from alpineroute.dem.edition import sample_line
from alpineroute.routing.summary import STEP_M, dplus_dminus
from alpineroute.utils import wgs84_to_l93

logger = logging.getLogger(__name__)

# cotations alpinisme -> ordinal pour tri
GRADE_ORDINAL = {
    "F": 1, "F+": 2,
    "PD-": 3, "PD": 4, "PD+": 5,
    "AD-": 6, "AD": 7, "AD+": 8,
    "D-": 9, "D": 10, "D+": 11,
    "TD-": 12, "TD": 13, "TD+": 14,
    "ED-": 15, "ED": 16, "ED+": 17,
    "ABO-": 18, "ABO": 19, "ABO+": 20,
}


def load_gpx(gpx_path):
    """Parse un fichier GPX, retourne [(lat, lon, alt), ...] ou None."""
    if not os.path.isfile(gpx_path):
        logger.warning("gpx manquant: %s", gpx_path)
        return None
    try:
        with open(gpx_path, "r", encoding="utf-8") as f:
            gpx = gpxpy.parse(f)
        points = []
        for track in gpx.tracks:
            for seg in track.segments:
                for pt in seg.points:
                    # <ele> absente -> None (0 fabriquait des D+ de 2000 m)
                    points.append((pt.latitude, pt.longitude, pt.elevation))
        if not points:
            logger.warning("gpx vide: %s", gpx_path)
            return None
        return points
    except (OSError, ValueError, gpxpy.gpx.GPXException) as e:
        logger.warning("erreur parsing gpx %s: %s", gpx_path, e)
        return None


def _haversine(lat1, lon1, lat2, lon2):
    """Distance haversine en metres."""
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def compute_stats(points):
    """Retourne (distance_m, dplus_m) depuis une liste de (lat, lon, alt)."""
    dist = 0.0
    dplus = 0.0
    for i in range(1, len(points)):
        lat1, lon1, alt1 = points[i - 1]
        lat2, lon2, alt2 = points[i]
        dist += _haversine(lat1, lon1, lat2, lon2)
        if alt1 is None or alt2 is None:
            continue
        dz = alt2 - alt1
        if dz > 0:
            dplus += dz
    return dist, dplus


def with_relief(points):
    """Altitudes du MNT quand l'edition couvre la trace, sinon celles du fichier.
    -> (points, D+ en m avec le seuil de l'app, None si aucune altitude)"""
    lat, lon = (np.array([p[i] for p in points], float) for i in (0, 1))
    z = np.array([np.nan if p[2] is None else p[2] for p in points], float)
    if len(points) > 1:
        line = shapely.linestrings(np.c_[wgs84_to_l93(lon, lat)])
        relief = line.length and sample_line(shapely.get_coordinates(line))
        if relief:
            z = np.where(np.isfinite(relief["dem"]), relief["dem"], z)
            # D+ lu tous les 5 m : entre deux points eloignes la trace monte et descend aussi
            s = np.linspace(0, line.length, max(int(line.length / STEP_M), 1) + 1)
            along = sample_line(shapely.get_coordinates(shapely.line_interpolate_point(line, s)))
            at = np.r_[0, np.cumsum(np.hypot(*np.diff(shapely.get_coordinates(line), axis=0).T))]
            ok = np.isfinite(z)
            up, _ = dplus_dminus(np.where(np.isfinite(along["dem"]), along["dem"], np.interp(s, at[ok], z[ok])))
        else:
            up, _ = dplus_dminus(z)
    else:
        up = 0.0
    known = np.isfinite(z)
    pts = [(p[0], p[1], round(float(v), 1) if k else None) for p, v, k in zip(points, z, known)]
    return pts, float(up) if known.any() else None


def route_to_geojson(entry, points, dplus_m=None):
    """Convertit une entry index + points en GeoJSON Feature."""
    coords = [[lon, lat, alt] for lat, lon, alt in points]
    dist_m, raw = compute_stats(points)
    dplus_m = raw if dplus_m is None else dplus_m
    return {
        "type": "Feature",
        "geometry": {
            "type": "LineString",
            "coordinates": coords,
        },
        "properties": {
            "massif": entry.get("massif"),
            "summit": entry.get("summit"),
            "voie": entry.get("voie"),
            "grade": entry.get("grade"),
            "distance_m": round(dist_m, 1),
            "dplus_m": round(dplus_m, 1),
        },
    }
