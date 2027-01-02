# resume d'un itineraire fini, d'ou qu'il vienne (reseau, hors sentier, raccord, trace GPX) :
# altitudes, denivele, duree du modele et soleil, tous lus sur le meme relief

import logging
from types import SimpleNamespace

import numpy as np
import shapely

from alpineroute.config import (
    DPLUS_SMOOTH_M, DPLUS_THRESHOLD_M, DURATION_FACTORS, HYPOXIA_ABOVE_M, HYPOXIA_PER_KM, SUN_SEGMENT_M, TRAIL_SPEED,
)
from alpineroute.cost import radiation
from alpineroute.cost.surface import FLAT_S_PER_M, hillslope_factor, roughness_factor
from alpineroute.cost.trails import get_trail_gdf
from alpineroute.dem.edition import sample_line
from alpineroute.routing.engine import pace
from alpineroute.utils import wgs84_to_l93

logger = logging.getLogger(__name__)

STEP_M = 5.0          # un point tous les 5 m
CHORD_M = 50.0        # la pente de marche se lit sur 50 m, comme pour le calage des vitesses
TRAIL_SNAP_M = 15.0   # plus pres d'une ligne OSM : sur le sentier


def dplus_dminus(z, threshold=DPLUS_THRESHOLD_M, step=None):
    """Denivele cumule ; une variation plus petite que le seuil est du bruit de relief.
    step : m entre deux points d'un profil regulier, lisse alors sur DPLUS_SMOOTH_M."""
    up = down = 0.0
    z = z[np.isfinite(z)]
    if len(z) == 0:
        return up, down
    n = int(DPLUS_SMOOTH_M / step) | 1 if step else 1
    if len(z) > n > 1:
        # les deux bouts gardent leur altitude : la fenetre s'y referme
        i, total = np.arange(len(z)), np.r_[0, np.cumsum(z)]
        half = np.minimum(np.minimum(i, i[::-1]), n // 2)
        z = (total[i + half + 1] - total[i - half]) / (2 * half + 1)
    ref = z[0]
    for v in z[1:]:
        if v - ref >= threshold:
            up += v - ref
            ref = v
        elif ref - v >= threshold:
            down += ref - v
            ref = v
    return up, down


def _resample(xy, z):
    keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 0.01]
    xy, z = xy[keep], z[keep]
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    n = max(int(round(d[-1] / STEP_M)), 1)
    s = np.linspace(0, d[-1], n + 1)
    ok = np.isfinite(z)
    zs = np.interp(s, d[ok], z[ok]) if ok.sum() > 1 else np.full(len(s), np.nan)
    at = np.interp(np.arange(len(keep)), np.flatnonzero(keep), d)      # position de chaque sommet d'origine
    return s, np.c_[np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])], zs, at


def trail_speed(xy, trails, dist=TRAIL_SNAP_M):
    """Vitesse relative du sentier OSM le plus proche de chaque point, 0 hors sentier."""
    out = np.zeros(len(xy))
    if len(trails):
        i, j = shapely.STRtree(trails.geometry.values).query_nearest(
            shapely.points(xy), max_distance=dist, all_matches=False)
        out[i] = trails["trail_class"].map(TRAIL_SPEED).fillna(1.0).to_numpy()[j]
    return out


def chord_seconds(length, grad, slope, roughness, speed):
    """Duree de marche de troncons d'une cinquantaine de metres, sans pause ni preference.
    grad : pente de marche signee (dz / distance), slope : versant (deg), speed : du sentier, 0 hors sentier."""
    on = speed > 0
    versant = np.where(on, hillslope_factor(slope, on_trail=True), hillslope_factor(slope))
    ground = np.where(on, 1 / np.where(on, speed, 1), roughness_factor(roughness))
    return length * FLAT_S_PER_M * np.array([pace(g) for g in np.atleast_1d(grad)]) * versant * ground


def served_by_trails(line, max_grade, distance_m):
    """Le trace [[lon, lat, z], ...] reste-t-il a distance_m d'un sentier du profil ?"""
    xy = _resample(*_prepare({"geometry": {"coordinates": line}}))[1]
    trails = nearby_trails(xy)
    if trails is None or len(trails) == 0:
        return False
    hard = [f"trail_t{g}" for g in range(max_grade + 1, 7)]
    return bool((trail_speed(xy, trails[~trails["trail_class"].isin(hard)], distance_m) > 0).all())


def nearby_trails(all_xy):
    """Sentiers OSM autour des traces, None si la couche manque (tout compte alors hors sentier)."""
    b = {"xmin": float(all_xy[:, 0].min()) - 200, "ymin": float(all_xy[:, 1].min()) - 200,
         "xmax": float(all_xy[:, 0].max()) + 200, "ymax": float(all_xy[:, 1].max()) + 200}
    return get_trail_gdf(b)


def _blocks(s, size):
    """Decoupe reguliere : bornes d'indices de blocs d'environ size metres."""
    n = max(int(round(s[-1] / size)), 1)
    return np.unique(np.searchsorted(s, np.linspace(0, s[-1], n + 1) - 1e-6))


def duration_range(moving_h, activity="hiking", hypoxia=0.0, pace=1.0):
    """Fourchette de la duree ecoulee, pauses comprises (heures).
    hypoxia : part ajoutee aux bornes hautes pour un marcheur non acclimate. pace : allure, 1 = celle du modele.
    Marcher vite ne baisse pas la borne la plus haute : elle fixe l'heure limite de depart."""
    p25, p50, p75, p90 = DURATION_FACTORS[activity]
    high = 1 + hypoxia
    careful, moving_h = moving_h / min(pace, 1.0), moving_h / pace
    return {"activity": activity, "moving_h": round(moving_h, 2), "p25_h": round(moving_h * p25, 2),
            "p50_h": round(moving_h * p50, 2), "p75_h": round(moving_h * p75 * high, 2),
            "p90_h": round(careful * p90 * high, 2)}


def _sun(s, xy, elapsed, terrain, month, lat, lon):
    """Ensoleillement par troncon. from_km / to_km et part de la duree ecoulee a mi-troncon."""
    horizons = radiation.read_horizons(xy)
    if horizons is None or terrain is None:
        return None
    slope = np.nan_to_num(terrain["slope"])
    aspect = np.nan_to_num(terrain["aspect"])       # plat : l'exposition ne compte pas
    table = radiation.sun_table(month, lat, lon, slope, aspect, horizons)
    cuts = _blocks(s, SUN_SEGMENT_M)
    total = max(elapsed[-1], 1e-9)
    return {
        "slot_h": radiation.SLOT_H,
        "segments": [{
            "from_km": round(s[a] / 1000, 3), "to_km": round(s[b] / 1000, 3),
            "at": round(float(elapsed[a] + elapsed[b]) / 2 / total, 4),
            "sun": [round(float(v), 2) for v in table[a:b + 1].mean(axis=0)],
        } for a, b in zip(cuts[:-1], cuts[1:])],
    }


def _prepare(feature):
    coords = feature["geometry"]["coordinates"]
    lonlat = np.array([c[:2] for c in coords], float)
    z = np.array([np.nan if len(c) < 3 or c[2] is None else c[2] for c in coords], float)
    return np.c_[wgs84_to_l93(lonlat[:, 0], lonlat[:, 1])], z


def _walk(line, trails, terrain):
    """Durees de marche le long d'une trace reechantillonnee, relief de l'edition d'abord."""
    s, xy, z, at = line
    if terrain is not None:
        z = np.where(np.isfinite(terrain["dem"]), terrain["dem"], z)
    cuts = _blocks(s, CHORD_M)
    a, b = cuts[:-1], cuts[1:]
    length = s[b] - s[a]
    grad = np.nan_to_num((z[b] - z[a]) / length)
    # sans la couche on ne sait pas : le plus lent, sinon le depart conseille serait trop tardif
    speed = np.zeros(len(xy)) if trails is None else trail_speed(xy, trails)

    def mean(v):
        c = np.r_[0, np.cumsum(np.nan_to_num(v))]
        return (c[b] - c[a]) / (b - a)

    # sans relief sous la trace, le versant est au moins aussi raide que la marche
    slope = np.degrees(np.arctan(np.abs(grad))) if terrain is None else mean(terrain["slope"])
    rough = np.zeros(len(a)) if terrain is None else mean(terrain["roughness"])
    share = mean(speed > 0)
    t = chord_seconds(length, grad, slope, rough, np.where(share >= 0.5, mean(speed) / np.maximum(share, 0.5), 0))
    return SimpleNamespace(s=s, xy=xy, z=z, at=at, terrain=terrain, cuts=cuts, t=t)


def moving_hours(lines):
    """Duree de marche du modele (h) de plusieurs traces [[lon, lat, z], ...], pour les comparer."""
    lines = [_resample(*_prepare({"geometry": {"coordinates": c}})) for c in lines]
    points = np.vstack([line[1] for line in lines])
    trails = nearby_trails(points)
    # tout le relief en une lecture : ces traces passent presque partout aux memes endroits
    terrain = sample_line(points)
    out, i = [], 0
    for line in lines:
        j = i + len(line[1])
        out.append(float(_walk(line, trails, terrain and {k: v[i:j] for k, v in terrain.items()}).t.sum()) / 3600)
        i = j
    return out


def _describe(feature, xy0, z0, trails, month, activity, acclimatized, pace):
    line = _resample(xy0, z0)
    w = _walk(line, trails, sample_line(line[1]))
    s, xy, z, at, terrain, t = w.s, w.xy, w.z, w.at, w.terrain, w.t
    a, b = w.cuts[:-1], w.cuts[1:]
    # pente inconnue, comptee a plat : ca se dit
    flat = round(float((s[b] - s[a])[~np.isfinite(z[a] + z[b])].sum()) / 1000, 2)
    elapsed = np.interp(s, s[w.cuts], np.r_[0, np.cumsum(t)])

    props = feature["properties"]
    if flat:
        props["flat_km"] = flat
    if trails is None:
        props["trails_unknown"] = True
    if np.isfinite(z).sum() > 1:
        up, down = dplus_dminus(z, step=STEP_M)
        props["dplus_m"], props["dminus_m"] = round(up), round(down)
    if terrain is not None:
        for c, v in zip(feature["geometry"]["coordinates"], np.interp(at, s, z)):
            if np.isfinite(v):
                c[2:] = [round(float(v), 1)]
    lack = 0.0
    if not acclimatized:
        above = np.maximum(np.nan_to_num((z[a] + z[b]) / 2) - HYPOXIA_ABOVE_M, 0) / 1000
        lack = HYPOXIA_PER_KM * float(np.average(above, weights=t))
    props["duration"] = duration_range(float(t.sum()) / 3600, activity, lack, pace)
    lon, lat = np.mean([c[:2] for c in feature["geometry"]["coordinates"]], axis=0)
    sunrise, sunset = radiation.daylight(month, lat, lon)
    props["daylight"] = {"month": month, "sunrise_h": round(sunrise, 2), "sunset_h": round(sunset, 2)}
    props["sun"] = _sun(s, xy, elapsed, terrain, month, lat, lon)


def summarize(features, month, activity="hiking", acclimatized=True, pace=1.0):
    """Complete les proprietes de chaque itineraire : dplus_m, dminus_m, duration, daylight, sun."""
    features = [f for f in features if f and len(f["geometry"]["coordinates"]) > 1]
    if not features:
        return
    lines = [_prepare(f) for f in features]
    trails = nearby_trails(np.vstack([xy for xy, _ in lines]))
    for f, (xy, z) in zip(features, lines):
        if len(np.unique(xy, axis=0)) > 1:
            _describe(f, xy, z, trails, month, activity, acclimatized, pace)
