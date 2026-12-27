# resume d'un itineraire fini, d'ou qu'il vienne (reseau, hors sentier, raccord, trace GPX) :
# altitudes, denivele, duree du modele et soleil, tous lus sur le meme relief

import logging

import numpy as np
import shapely

from alpineroute.config import DPLUS_THRESHOLD_M, SUN_SEGMENT_M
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


def dplus_dminus(z, threshold=DPLUS_THRESHOLD_M):
    """Denivele cumule ; une variation plus petite que le seuil est du bruit de relief."""
    up = down = 0.0
    z = z[np.isfinite(z)]
    if len(z) == 0:
        return up, down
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


def _near_lines(xy, lines, dist):
    out = np.zeros(len(xy), bool)
    if len(lines):
        tree = shapely.STRtree(lines)
        out[np.unique(tree.query(shapely.points(xy), predicate="dwithin", distance=dist)[0])] = True
    return out


def chord_seconds(length, grad, slope, roughness, on_trail):
    """Duree de marche de troncons d'une cinquantaine de metres, sans pause ni preference.
    grad : pente de marche signee (dz / distance), slope : versant (deg)."""
    on = np.asarray(on_trail)
    versant = np.where(on, hillslope_factor(slope, on_trail=True), hillslope_factor(slope))
    ground = np.where(on, 1.0, roughness_factor(roughness))
    return length * FLAT_S_PER_M * np.array([pace(g) for g in np.atleast_1d(grad)]) * versant * ground


def _trail_lines(all_xy):
    """Lignes OSM autour des traces, None si la couche manque (tout compte alors comme sentier)."""
    b = {"xmin": float(all_xy[:, 0].min()) - 50, "ymin": float(all_xy[:, 1].min()) - 50,
         "xmax": float(all_xy[:, 0].max()) + 50, "ymax": float(all_xy[:, 1].max()) + 50}
    trails = get_trail_gdf(b)
    return None if trails is None else trails.geometry.values


def _blocks(s, size):
    """Decoupe reguliere : bornes d'indices de blocs d'environ size metres."""
    n = max(int(round(s[-1] / size)), 1)
    return np.unique(np.searchsorted(s, np.linspace(0, s[-1], n + 1) - 1e-6))


def _sun(s, xy, elapsed, terrain, month, lat, lon):
    """Ensoleillement par troncon. from_km / to_km et part de la duree ecoulee a mi-troncon."""
    horizons = radiation.read_horizons(xy)
    if horizons is None or terrain is None:
        return None
    slope = np.nan_to_num(terrain["slope"])
    aspect = np.nan_to_num(terrain["aspect"])       # plat : l'exposition ne compte pas
    table = radiation.sun_table(month, lat, lon, slope, aspect, horizons)
    cuts = _blocks(s, SUN_SEGMENT_M)
    sunrise, sunset = radiation.daylight(month, lat, lon)
    total = max(elapsed[-1], 1e-9)
    return {
        "month": month, "slot_h": radiation.SLOT_H, "sunrise_h": round(sunrise, 2), "sunset_h": round(sunset, 2),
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


def _describe(feature, xy0, z0, trails, month):
    s, xy, z, at = _resample(xy0, z0)
    terrain = sample_line(xy)
    if terrain is not None:
        z = np.where(np.isfinite(terrain["dem"]), terrain["dem"], z)
    cuts = _blocks(s, CHORD_M)
    a, b = cuts[:-1], cuts[1:]
    length = s[b] - s[a]
    grad = np.nan_to_num((z[b] - z[a]) / length)
    on_pt = np.ones(len(xy), bool) if trails is None else _near_lines(xy, trails, TRAIL_SNAP_M)

    def mean(v):
        c = np.r_[0, np.cumsum(np.nan_to_num(v))]
        return (c[b] - c[a]) / (b - a)

    # sans relief sous la trace, le versant est au moins aussi raide que la marche
    slope = np.degrees(np.arctan(np.abs(grad))) if terrain is None else mean(terrain["slope"])
    rough = np.zeros(len(a)) if terrain is None else mean(terrain["roughness"])
    on = mean(on_pt.astype(float)) >= 0.5
    t = chord_seconds(length, grad, slope, rough, on)
    elapsed = np.interp(s, s[cuts], np.r_[0, np.cumsum(t)])

    props = feature["properties"]
    if np.isfinite(z).sum() > 1:
        up, down = dplus_dminus(z)
        props["dplus_m"], props["dminus_m"] = round(up), round(down)
    if terrain is not None:
        for c, v in zip(feature["geometry"]["coordinates"], np.interp(at, s, z)):
            if np.isfinite(v):
                c[2:] = [round(float(v), 1)]
    props["moving_h"] = round(float(t.sum()) / 3600, 2)
    lon, lat = np.mean([c[:2] for c in feature["geometry"]["coordinates"]], axis=0)
    props["sun"] = _sun(s, xy, elapsed, terrain, month, lat, lon)


def summarize(features, month):
    """Complete les proprietes de chaque itineraire. Un echec laisse l'itineraire tel quel."""
    features = [f for f in features if f and len(f["geometry"]["coordinates"]) > 1]
    if not features:
        return
    lines = [_prepare(f) for f in features]
    trails = _trail_lines(np.vstack([xy for xy, _ in lines]))
    for f, (xy, z) in zip(features, lines):
        if len(np.unique(xy, axis=0)) > 1:
            _describe(f, xy, z, trails, month)
