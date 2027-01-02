# outils geo du banc : lecture des traces, MNT echantillonne, D+
# tout en L93 (m) ; les traces de reference vivent hors depot (ALPINEROUTE_REFSET_DIR)

import json
import math
import os

import gpxpy
import numpy as np
from pyproj import Transformer

TO93 = Transformer.from_crs(4326, 2154, always_xy=True)
TO84 = Transformer.from_crs(2154, 4326, always_xy=True)
REFSET_DIR = os.environ.get("ALPINEROUTE_REFSET_DIR",
                            os.path.expanduser("~/Documents/AlpineRoute-hors-depot/refset"))


PUBLIC_COUPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refset", "couples.json")


def private_couples_path(refset_dir=None):
    # traces de l'auteur : depart / arrivee / date restent hors depot
    return os.path.join(refset_dir or REFSET_DIR, "couples_prives.json")


def third_party_path(refset_dir=None):
    # traces sans licence ouverte (visugpx, sorties camptocamp, osm) : ici tout ce qui les situe ou les date
    return os.path.join(refset_dir or REFSET_DIR, "couples_tiers.json")


def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_couples(refset_dir=None):
    """Couples complets. Sans les manifestes prives, il ne reste que les topos publiables."""
    third = {c["id"]: c for c in _read(third_party_path(refset_dir))}
    out = [{**c, **third.get(c["id"], {})} for c in _read(PUBLIC_COUPLES)] + _read(private_couples_path(refset_dir))
    return sorted((c for c in out if "start_lonlat" in c), key=lambda c: c["id"])


def to93(lon, lat):
    x, y = TO93.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.c_[x, y]


def to84(xy):
    lon, lat = TO84.transform(xy[:, 0], xy[:, 1])
    return np.c_[lon, lat]


# ---- geometrie ----

def cum(xy):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]


def length(xy):
    return float(cum(xy)[-1]) if len(xy) > 1 else 0.0


def sampled(xy, step=1.0):
    """-> (un point tous les step m, son abscisse sur la ligne d'origine).
    Cumuler la ligne reechantillonnee donnerait moins : elle coupe les virages."""
    d = cum(xy)
    if d[-1] == 0:
        return xy[:1], d[:1]
    s = np.r_[np.arange(0, d[-1], step), d[-1]]
    return np.c_[np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])], s


def densify(xy, step=1.0):
    return sampled(xy, step)[0]


def dedup(xy, tol=0.5):
    keep = [0]
    for i in range(1, len(xy)):
        if math.hypot(*(xy[i] - xy[keep[-1]])) >= tol:
            keep.append(i)
    return np.array(keep)


# ---- MNT ----

class Mnt:
    """MNT en memoire, echantillonne au plus proche ; nan hors emprise / nodata."""

    def __init__(self, z, transform, nodata=None):
        self.z_arr = np.asarray(z, dtype=np.float32)
        self.tr = transform
        self.inv = ~transform
        self.nodata = nodata

    def z(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        c, r = self.inv @ (xy[:, 0], xy[:, 1])
        r = np.floor(r).astype(int)
        c = np.floor(c).astype(int)
        out = np.full(len(xy), np.nan)
        ok = (r >= 0) & (r < self.z_arr.shape[0]) & (c >= 0) & (c < self.z_arr.shape[1])
        v = self.z_arr[r[ok], c[ok]].astype(float)
        if self.nodata is not None:
            v[v == self.nodata] = np.nan
        v[v < -1000] = np.nan
        out[ok] = v
        return out


# ---- altitudes ----

def dplus_hyst(z, step, thr=5.0, smooth_m=25.0):
    """D+ d'un profil a un point tous les step m, lisse sur smooth_m : le brut depend du point de depart."""
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    if len(z) < 2:
        return float("nan")
    n = int(smooth_m / step) | 1
    if len(z) > n:
        z = np.r_[z[0], np.convolve(np.pad(z, n // 2, mode="edge"), np.ones(n) / n, "valid")[1:-1], z[-1]]
    tot, ref = 0.0, z[0]
    for v in z[1:]:
        if v - ref >= thr:
            tot += v - ref
            ref = v
        elif ref - v >= thr:
            ref = v
    return tot


# ---- traces de reference ----

def read_gpx(path):
    """(n, 3) lon, lat, ele (nan si absente), segments concatenes"""
    with open(path, encoding="utf-8") as f:
        g = gpxpy.parse(f)
    pts = [(p.longitude, p.latitude, p.elevation if p.elevation is not None else np.nan)
           for t in g.tracks for s in t.segments for p in s.points]
    if not pts:
        pts = [(p.longitude, p.latitude, np.nan) for r in g.routes for p in r.points]
    return np.array(pts, float).reshape(-1, 3)


def lonlat(couple, refset_dir=None):
    """tous les points (lon, lat) de la trace d'un couple"""
    root = refset_dir or REFSET_DIR
    src = couple["source_file"]
    if not src.endswith(".gpx"):
        # itineraire de topo camptocamp : geom_detail en EPSG:3857
        with open(os.path.join(root, src + ".json"), encoding="utf-8") as f:
            j = json.load(f)
        g = json.loads(j["geometry"]["geom_detail"])
        lines = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        c = np.array([p[:2] for line in lines for p in line], float)
        lon = c[:, 0] * 180 / 20037508.34
        lat = np.degrees(2 * np.arctan(np.exp(c[:, 1] / 20037508.34 * math.pi)) - math.pi / 2)
        return np.c_[lon, lat]
    return read_gpx(os.path.join(root, src))[:, :2]


def reference_xy(couple, refset_dir=None):
    """trace de reference du couple en L93, coupee a point_range, sans doublons"""
    a = lonlat(couple, refset_dir)
    i0, i1 = couple["point_range"]
    xy = to93(a[i0:i1 + 1, 0], a[i0:i1 + 1, 1])
    return xy[dedup(xy)]
