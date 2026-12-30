# edition de donnees : dossier prepare sur le PC (backend/scripts/build_*.py), lu par le calcul
# <EDITION_DIR>/current.txt = nom de la version active, <EDITION_DIR>/<version>/manifest.json
# rien ici ne touche le reseau

import hashlib
import json
import os

import numpy as np
from numba import njit
from rasterio.transform import from_origin
from rasterio.windows import Window

from alpineroute.calc_scope import open_raster
from alpineroute.config import EDITION_DIR, NODATA_VALUE, ROUGHNESS_RADIUS_M
from alpineroute.dem.terrain import compute_roughness
from alpineroute.utils import DataNotFoundError, l93_to_wgs84, wgs84_to_l93

_cache = {"key": None, "dir": None, "manifest": None, "sig": None}


def _load():
    """Relit manifest.json seulement s'il a bouge. Pas d'edition -> tout a None."""
    try:
        with open(os.path.join(EDITION_DIR, "current.txt"), encoding="utf-8") as f:
            d = os.path.join(EDITION_DIR, f.read().strip())
        path = os.path.join(d, "manifest.json")
        key = (path, os.stat(path).st_mtime_ns)
    except OSError:
        return {"dir": None, "manifest": None, "sig": None}
    if _cache["key"] != key:
        with open(path, "rb") as f:
            raw = f.read()
        _cache.update(key=key, dir=d, manifest=json.loads(raw),
                      sig=hashlib.sha256(raw).hexdigest()[:12])
    return _cache


def component(name):
    """Bloc du manifeste (osm, mnt, glaciers...) ou None."""
    m = _load()["manifest"]
    return m.get(name) if m else None


def version():
    """Nom de l'edition active (sa date), None sans edition."""
    m = _load()["manifest"]
    return m.get("version") if m else None


def signature():
    # entre dans la cle du cache de cout
    return _load()["sig"] or ""


def file_path(rel):
    d = _load()["dir"]
    if d is None:
        raise DataNotFoundError(f"pas d'edition de donnees dans {EDITION_DIR}")
    p = os.path.join(d, rel)
    if not os.path.exists(p):
        raise DataNotFoundError(f"absent de l'edition: {rel}")
    return p


def covers(name, bbox_l93):
    """L'emprise du bloc contient-elle toute la bbox ?"""
    c = component(name)
    if c is None:
        return False
    w, s, e, n = c["bbox_wgs84"]
    corners = [l93_to_wgs84(bbox_l93[x], bbox_l93[y]) for x in ("xmin", "xmax") for y in ("ymin", "ymax")]
    return all(w <= lon <= e and s <= lat <= n for lon, lat in corners)


def read_vector(name, rel, bbox_l93):
    """Entites d'un fichier vecteur (L93) qui touchent la bbox. Leve si non couvert."""
    if not covers(name, bbox_l93):
        raise DataNotFoundError(f"emprise hors de l'edition ({name})")
    return read_features(rel, bbox_l93)


def read_features(rel, bbox_l93):
    import geopandas as gpd
    b = bbox_l93
    return gpd.read_file(file_path(rel), bbox=(b["xmin"], b["ymin"], b["xmax"], b["ymax"]))


# --- MNT, pente, exposition : tuiles de 1 km a 1 m, nommees par leur coin NW comme l'IGN ---

MNT_RES = 1
READ_MAX_PX = 10_000_000
SLOPE_STEP = 0.5       # deg par unite, uint8
ASPECT_STEP = 1.5
ASPECT_FLAT = 254
U8_NODATA = 255


def encode_slope(slope):
    out = np.round(np.clip(slope, 0, 90) / SLOPE_STEP).astype(np.uint8)
    out[slope == NODATA_VALUE] = U8_NODATA
    return out


def encode_aspect(aspect, slope):
    out = (np.round(np.clip(aspect, 0, 360) / ASPECT_STEP) % 240).astype(np.uint8)
    out[aspect == NODATA_VALUE] = ASPECT_FLAT
    out[slope == NODATA_VALUE] = U8_NODATA
    return out


def _decode(u8, step):
    out = u8.astype(np.float32) * step
    out[u8 >= ASPECT_FLAT] = NODATA_VALUE
    return out


def inside(name, b):
    """La bbox tient-elle dans le rectangle L93 du bloc ?"""
    c = component(name)
    if c is None:
        return False
    p = c["bbox_l93"]
    return p[0] <= b["xmin"] and p[1] <= b["ymin"] and b["xmax"] <= p[2] and b["ymax"] <= p[3]


def _inside_mnt(b):
    return inside("mnt", b)


def has_terrain(bbox_l93):
    """Le relief de toute la bbox est-il dans l'edition ? (sinon il faudrait le telecharger)"""
    return _inside_mnt(bbox_l93)


def clamp_bbox(bboxes, start, end, resolution):
    """Depart et arrivee (lat, lon) dans l'edition : la marge s'arrete au bord du perimetre,
    sinon quelques km de trop feraient tout repasser par l'IGN. Sinon bboxes inchange."""
    c = component("mnt")
    if c is None or resolution < MNT_RES:
        return bboxes
    x0, y0, x1, y1 = c["bbox_l93"]
    for lat, lon in (start, end):
        x, y = wgs84_to_l93(lon, lat)
        if not (x0 < x < x1 and y0 < y < y1):
            return bboxes
    b = bboxes["bbox_l93"]
    b = {"xmin": max(b["xmin"], x0), "ymin": max(b["ymin"], y0),
         "xmax": min(b["xmax"], x1), "ymax": min(b["ymax"], y1)}
    lon0, lat0 = l93_to_wgs84(b["xmin"], b["ymin"])
    lon1, lat1 = l93_to_wgs84(b["xmax"], b["ymax"])
    return {"bbox_l93": b, "bbox_wgs84": {"lon_min": lon0, "lat_min": lat0,
                                          "lon_max": lon1, "lat_max": lat1}}


def _read_layer(layer, b, keys, fill, dtype):
    out = np.full((b["ymax"] - b["ymin"], b["xmax"] - b["xmin"]), fill, dtype=dtype)
    for key in keys:
        tx, ty = (int(v) * 1000 for v in key.split("-"))
        x0, x1 = max(tx, b["xmin"]), min(tx + 1000, b["xmax"])
        y0, y1 = max(ty - 1000, b["ymin"]), min(ty, b["ymax"])
        if x0 >= x1 or y0 >= y1:
            continue
        with open_raster(file_path(f"mnt/{key}_{layer}.tif")) as ds:
            win = Window(x0 - tx, ty - y1, x1 - x0, y1 - y0)
            out[b["ymax"] - y1:b["ymax"] - y0, x0 - b["xmin"]:x1 - b["xmin"]] = ds.read(1, window=win)
    return out


def _read_coarse(b, keys):
    """Cellules dont le relief vient de Copernicus a 30 m et pas du Lidar."""
    c = component("mnt")
    whole, mixed = set(c.get("coarse_tiles") or ()), set(c.get("mixed_tiles") or ())
    out = np.zeros((b["ymax"] - b["ymin"], b["xmax"] - b["xmin"]), bool)
    for key in whole.intersection(keys):
        tx, ty = (int(v) * 1000 for v in key.split("-"))
        out[max(b["ymax"] - ty, 0):max(b["ymax"] - ty + 1000, 0), max(tx - b["xmin"], 0):max(tx + 1000 - b["xmin"], 0)] = True
    if mixed.intersection(keys):
        out |= _read_layer("coarse", b, sorted(mixed.intersection(keys)), 0, np.uint8) > 0
    return out


@njit(cache=True, nogil=True)
def _block_mean(a, k):
    """Moyenne par blocs de k x k, les cellules sans donnee ne comptent pas."""
    h, w = a.shape[0] // k, a.shape[1] // k
    out = np.empty((h, w), dtype=np.float32)
    for r in range(h):
        for c in range(w):
            total, n = 0.0, 0
            for i in range(r * k, r * k + k):
                for j in range(c * k, c * k + k):
                    if a[i, j] != NODATA_VALUE:
                        total += a[i, j]
                        n += 1
            out[r, c] = total / n if n else NODATA_VALUE
    return out


def _read_reduced(b, keys, k):
    """MNT et rugosite a k metres, lus par bandes : la grille a 1 m n'est jamais entiere en
    memoire. La rugosite se calcule a 1 m puis se moyenne, sinon elle change avec la maille."""
    h = (b["ymax"] - b["ymin"]) // k * k
    # bandes d'1 km de haut au plus, moins si la zone est large
    step = max(min(1000, READ_MAX_PX // (b["xmax"] - b["xmin"])) // k, 1) * k
    halo = int(2 * ROUGHNESS_RADIUS_M / MNT_RES)
    dems, roughs, coarse = [], [], []
    w = (b["xmax"] - b["xmin"]) // k
    for r in range(0, h, step):
        r1 = min(r + step, h)
        a, z = max(r - halo, 0), min(r1 + halo, h)
        band = {**b, "ymax": b["ymax"] - a, "ymin": b["ymax"] - z}
        dem = _read_layer("dem", band, keys, NODATA_VALUE, np.float32)
        inner = slice(r - a, r1 - a)
        dems.append(_block_mean(dem[inner], k))
        roughs.append(_block_mean(compute_roughness(dem, MNT_RES)[inner], k))
        c = _read_coarse({**b, "ymax": b["ymax"] - r, "ymin": b["ymax"] - r1}, keys)
        coarse.append(c[:, :w * k].reshape((r1 - r) // k, k, w, k).any(axis=(1, 3)))
    return np.concatenate(dems), np.concatenate(roughs), np.concatenate(coarse)


def read_terrain(bbox_l93, resolution):
    """MNT de l'edition sur la bbox, sans reseau. None si pas couvert (la voie IGN prend le relais).
    -> dict dem, transform, roughness, coarse, slope, aspect (les deux derniers None si resolution > 1 m)."""
    k = int(resolution)
    if k < MNT_RES or k != resolution or not _inside_mnt(bbox_l93):
        return None
    b = {n: int(v) for n, v in bbox_l93.items()}
    if any(b[n] != bbox_l93[n] for n in b):
        return None
    have = component("mnt")["tiles"]
    keys = [f"{x:04d}-{y:04d}"
            for x in range(b["xmin"] // 1000, -(-b["xmax"] // 1000))
            for y in range(b["ymin"] // 1000 + 1, -(-b["ymax"] // 1000) + 1)]
    keys = [key for key in keys if key in have]   # une absente : ni Lidar HD ni Copernicus
    if not keys:
        return None
    transform = from_origin(b["xmin"], b["ymax"], resolution, resolution)
    if k > 1:
        dem, rough, coarse = _read_reduced(b, keys, k)
        return {"dem": dem, "transform": transform, "roughness": rough, "coarse": coarse,
                "slope": None, "aspect": None}
    dem = _read_layer("dem", b, keys, NODATA_VALUE, np.float32)
    return {"dem": dem, "transform": transform, "roughness": compute_roughness(dem, MNT_RES),
            "coarse": _read_coarse(b, keys),
            "slope": _decode(_read_layer("slope", b, keys, U8_NODATA, np.uint8), SLOPE_STEP),
            "aspect": _decode(_read_layer("aspect", b, keys, U8_NODATA, np.uint8), ASPECT_STEP)}


def sample_line(xy, names=("dem", "slope", "aspect", "roughness")):
    """Relief sous une suite de points L93, tuile par tuile. NaN hors de l'edition. names : couches lues, dem toujours.
    -> dict dem, slope, aspect, roughness (n,) et coarse (bool, relief a 30 m), None si l'edition ne couvre
    aucun point."""
    c = component("mnt")
    if c is None:
        return None
    tiles = np.c_[np.floor(xy[:, 0] / 1000), np.ceil(xy[:, 1] / 1000)].astype(int)
    halo = int(2 * ROUGHNESS_RADIUS_M / MNT_RES)
    out = {n: np.full(len(xy), np.nan) for n in names}
    out["coarse"] = np.zeros(len(xy), bool)
    for tx, ty in np.unique(tiles, axis=0):
        if f"{tx:04d}-{ty:04d}" not in c["tiles"]:
            continue
        here = np.flatnonzero((tiles == (tx, ty)).all(axis=1))
        x, y = xy[here, 0], xy[here, 1]
        b = {"xmin": int(x.min()) - halo, "xmax": int(x.max()) + halo + 1,
             "ymin": int(y.min()) - halo, "ymax": int(y.max()) + halo + 1}
        keys = [k for k in (f"{i:04d}-{j:04d}" for i in (tx - 1, tx, tx + 1) for j in (ty - 1, ty, ty + 1))
                if k in c["tiles"]]
        rc = np.ceil(b["ymax"] - y).astype(int) - 1, np.floor(x).astype(int) - b["xmin"]
        dem = _read_layer("dem", b, keys, NODATA_VALUE, np.float32)
        read = {"dem": lambda: dem, "roughness": lambda: compute_roughness(dem, MNT_RES),
                "slope": lambda: _decode(_read_layer("slope", b, keys, U8_NODATA, np.uint8), SLOPE_STEP),
                "aspect": lambda: _decode(_read_layer("aspect", b, keys, U8_NODATA, np.uint8), ASPECT_STEP)}
        out["coarse"][here] = _read_coarse(b, keys)[rc]
        for name in names:
            v = read[name]()[rc]
            out[name][here] = np.where(v == NODATA_VALUE, np.nan, v)
    return out if np.isfinite(out["dem"]).any() else None
