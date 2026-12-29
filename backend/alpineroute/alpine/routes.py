# parsing GPX, stats, conversion GeoJSON pour les traces alpine

import os
import logging

import gpxpy
import gpxpy.gpx
import numpy as np
import shapely

from alpineroute.config import GPX_DIR, GPX_HOLE_M, GPX_SEGMENT_GAP_M, LOCAL_GPX_DIR
from alpineroute.dem.edition import sample_line
from alpineroute.routing.summary import STEP_M, dplus_dminus
from alpineroute.utils import haversine_km, wgs84_to_l93

logger = logging.getLogger(__name__)

LOCAL_PREFIX = "local/"

def gpx_path(rel, root=None):
    """Chemin d'une trace de l'index ; local/... vient de la bibliotheque privee du PC."""
    if rel.startswith(LOCAL_PREFIX):
        return os.path.join(LOCAL_GPX_DIR, rel[len(LOCAL_PREFIX):])
    return os.path.join(root or GPX_DIR, rel)


def _holes(points, limit_m):
    """Coupe une suite de points aux sauts de plus de limit_m."""
    parts = [[points[0]]]
    for a, b in zip(points[:-1], points[1:]):
        if 1000 * haversine_km(a[0], a[1], b[0], b[1]) > limit_m:
            parts.append([])
        parts[-1].append(b)
    return parts


def load_gpx(path, drawn=True):
    """Morceaux d'une trace, [[(lat, lon, alt), ...], ...], None si illisible.
    Coupee entre deux segments GPX eloignes, et aux sauts d'un releve (une trace dessinee a de longs traits droits)."""
    if not os.path.isfile(path):
        logger.warning("gpx manquant: %s", path)
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            gpx = gpxpy.parse(f)
    except (OSError, ValueError, gpxpy.gpx.GPXException) as e:
        logger.warning("erreur parsing gpx %s: %s", path, e)
        return None
    lines = [seg.points for track in gpx.tracks for seg in track.segments] or [r.points for r in gpx.routes]
    parts = []
    for line in lines:
        # <ele> absente -> None (0 fabriquait des D+ de 2000 m)
        pts = [(pt.latitude, pt.longitude, pt.elevation) for pt in line]
        if not pts:
            continue
        new = [pts] if drawn else _holes(pts, GPX_HOLE_M)
        if parts and 1000 * haversine_km(*parts[-1][-1][:2], *new[0][0][:2]) <= GPX_SEGMENT_GAP_M:
            parts[-1] += new.pop(0)
        parts += new
    parts = [p for p in parts if len(p) > 1]
    if not parts:
        logger.warning("gpx vide: %s", path)
        return None
    return parts


def compute_stats(points):
    """Retourne (distance_m, dplus_m) depuis une liste de (lat, lon, alt)."""
    dist = 0.0
    dplus = 0.0
    for i in range(1, len(points)):
        lat1, lon1, alt1 = points[i - 1]
        lat2, lon2, alt2 = points[i]
        dist += 1000 * haversine_km(lat1, lon1, lat2, lon2)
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


def route_to_geojson(entry, parts, dplus_m=None):
    """Convertit une entree d'index et ses morceaux en GeoJSON Feature."""
    lines = [[[lon, lat, alt] for lat, lon, alt in points] for points in parts]
    dist_m, raw = (sum(v) for v in zip(*(compute_stats(points) for points in parts)))
    dplus_m = raw if dplus_m is None else dplus_m
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": lines[0]} if len(lines) == 1 else
                    {"type": "MultiLineString", "coordinates": lines},
        "properties": {
            **{k: entry.get(k) for k in ("massif", "summit", "voie", "grade", "origin")},
            "distance_m": round(dist_m, 1),
            "dplus_m": round(dplus_m, 1),
        },
    }
