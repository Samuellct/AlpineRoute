# outils geo du banc : lecture des traces, MNT echantillonne, D+, Tobler
# tout en L93 (m) ; les traces de reference vivent hors depot (ALPINEROUTE_REFSET_DIR)

import json
import math
import os

import gpxpy
import numpy as np
import rasterio
from pyproj import Transformer

TO93 = Transformer.from_crs(4326, 2154, always_xy=True)
TO84 = Transformer.from_crs(2154, 4326, always_xy=True)
REFSET_DIR = os.environ.get("ALPINEROUTE_REFSET_DIR",
                            os.path.expanduser("~/Documents/AlpineRoute-hors-depot/refset"))


PUBLIC_COUPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refset", "couples.json")


def private_couples_path(refset_dir=None):
    # traces de l'auteur : depart / arrivee / date restent hors depot
    return os.path.join(refset_dir or REFSET_DIR, "couples_prives.json")


def load_couples(refset_dir=None):
    with open(PUBLIC_COUPLES, encoding="utf-8") as f:
        out = json.load(f)
    priv = private_couples_path(refset_dir)
    if os.path.exists(priv):
        with open(priv, encoding="utf-8") as f:
            out += json.load(f)
    return sorted(out, key=lambda c: c["id"])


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


def densify(xy, step=1.0):
    d = cum(xy)
    if d[-1] == 0:
        return xy[:1]
    s = np.r_[np.arange(0, d[-1], step), d[-1]]
    return np.c_[np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])]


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

    @classmethod
    def from_path(cls, path):
        with rasterio.open(path) as ds:
            return cls(ds.read(1), ds.transform, ds.nodata)

    def z(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        c, r = self.inv * (xy[:, 0], xy[:, 1])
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


# ---- altitudes et temps ----

def dplus_hyst(z, thr=5.0):
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    if len(z) < 2:
        return float("nan")
    tot, ref = 0.0, z[0]
    for v in z[1:]:
        if v - ref >= thr:
            tot += v - ref
            ref = v
        elif ref - v >= thr:
            ref = v
    return tot


def tobler_time(xy, z, seg=50.0):
    """temps de marche (s), Tobler par troncons de ~seg m, pente entre extremites"""
    d = cum(xy)
    t, i0 = 0.0, 0
    for i in range(1, len(xy)):
        if d[i] - d[i0] >= seg or i == len(xy) - 1:
            dist = d[i] - d[i0]
            if dist > 0 and np.isfinite(z[i]) and np.isfinite(z[i0]):
                v = 6.0 * math.exp(-3.5 * abs((z[i] - z[i0]) / dist + 0.05)) / 3.6
                t += dist / max(v, 0.05)
            i0 = i
    return t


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


def reference_xy(couple, refset_dir=None):
    """trace de reference du couple en L93, coupee a point_range, sans doublons"""
    root = refset_dir or REFSET_DIR
    src = couple["source_file"]
    if src.startswith("c2c-route/"):
        # itineraire de topo camptocamp : geom_detail en EPSG:3857
        with open(os.path.join(root, src + ".json"), encoding="utf-8") as f:
            j = json.load(f)
        g = json.loads(j["geometry"]["geom_detail"])
        lines = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        c = np.array([p[:2] for line in lines for p in line], float)
        lon = c[:, 0] * 180 / 20037508.34
        lat = np.degrees(2 * np.arctan(np.exp(c[:, 1] / 20037508.34 * math.pi)) - math.pi / 2)
        a = np.c_[lon, lat]
    else:
        a = read_gpx(os.path.join(root, src))[:, :2]
    i0, i1 = couple["point_range"]
    xy = to93(a[i0:i1 + 1, 0], a[i0:i1 + 1, 1])
    return xy[dedup(xy)]
