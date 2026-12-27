# horizons de l'edition : hauteur du relief dans 36 directions, une valeur tous les 10 m
# de quoi savoir si un point est au soleil a n'importe quelle date et heure, sans calcul lourd
# usage : conda run -n alpineroute python backend/scripts/build_horizons.py --version 2026-12-24
# apres build_edition.py (meme emprise) ; au-dela du lidar le relief vient de Copernicus 30 m

import argparse
import math
import os
import time

import _edition
import numba
import numpy as np
import rasterio
from numba import njit, prange
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from alpineroute.config import DEM_CACHE_DIR, NODATA_VALUE
from alpineroute.cost.radiation import HORIZON_FILE, HORIZON_STEP_DEG
from alpineroute.dem.download import download_copernicus_tile
from alpineroute.utils import l93_to_wgs84

RES = 10
N_AZIMUTHS = 36
REACH_M = 20000
THREADS = 4          # d'autres trucs tournent sur le PC
CURVATURE = 0.87 / (2 * 6371000)     # rondeur de la terre, refraction comprise (31 m a 20 km)


def distances():
    """Pas d'une cellule jusqu'a 300 m, puis 4 % de plus a chaque fois : aucune crete sautee."""
    out, d = [], 1.0
    while d * RES <= REACH_M:
        out.append(d)
        d = d + 1 if d < 30 else d * 1.04
    return np.array(out)


@njit(parallel=True, cache=True)
def horizons(z, pad, h, w, dist, n_az, step_deg):
    """z : relief avec pad cellules de marge. -> (h, w, n_az) uint8, en pas de step_deg."""
    out = np.zeros((h, w, n_az), dtype=np.uint8)
    for r in prange(h):
        for a in range(n_az):
            az = 2 * math.pi * a / n_az
            dx, dy = math.sin(az), -math.cos(az)
            for c in range(w):
                z0 = z[r + pad, c + pad]
                if np.isnan(z0):
                    continue
                best = 0.0
                for d in dist:
                    m = d * RES
                    v = z[r + pad + int(round(dy * d)), c + pad + int(round(dx * d))]
                    t = (v - z0 - m * m * CURVATURE) / m
                    if t > best:        # faux si v est nan
                        best = t
                out[r, c, a] = int(round(math.degrees(math.atan(best)) / step_deg))
    return out


def far_relief(bbox, shape, transform):
    x0, y0, x1, y1 = bbox
    corners = [l93_to_wgs84(x, y) for x in (x0, x1) for y in (y0, y1)]
    lons, lats = zip(*corners)
    z = np.full(shape, np.nan, np.float32)
    cache = os.path.join(DEM_CACHE_DIR, "copernicus")
    for la in range(math.floor(min(lats)), math.floor(max(lats)) + 1):
        for lo in range(math.floor(min(lons)), math.floor(max(lons)) + 1):
            name = f"Copernicus_DSM_COG_10_N{la:02d}_00_E{lo:03d}_00_DEM"
            path = download_copernicus_tile(name, cache)
            if path is None:
                raise SystemExit(f"tuile {name} absente, relancer")
            with rasterio.open(path) as ds:
                part = np.full(shape, np.nan, np.float32)
                reproject(rasterio.band(ds, 1), part, dst_transform=transform, dst_crs="EPSG:2154",
                          dst_nodata=np.nan, resampling=Resampling.bilinear)
            z = np.where(np.isnan(z), part, z)
    return z


def near_relief(z, folder, tiles, x0, y1):
    """Pose les tuiles lidar (moyenne sur 10 m) par-dessus Copernicus."""
    n = 1000 // RES
    for key in tiles:
        tx, ty = (int(v) * 1000 for v in key.split("-"))
        with rasterio.open(os.path.join(folder, f"{key}_dem.tif")) as ds:
            a = ds.read(1)
        a = np.where(a == NODATA_VALUE, np.nan, a).reshape(n, RES, n, RES)
        count = np.isfinite(a).sum(axis=(1, 3))
        mean = np.nansum(a, axis=(1, 3)) / np.maximum(count, 1)
        r, c = (y1 - ty) // RES, (tx - x0) // RES
        view = z[r:r + n, c:c + n]
        view[count > 0] = mean[count > 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    a = ap.parse_args()
    t0 = time.time()
    mnt = _edition.load_manifest(a.version).get("mnt")
    if mnt is None:
        raise SystemExit("lancer build_edition.py d'abord")
    folder = _edition.version_dir(a.version)
    x0, y0, x1, y1 = mnt["bbox_l93"]
    h, w = (y1 - y0) // RES, (x1 - x0) // RES
    dist = distances()
    pad = int(dist[-1]) + 2
    m = pad * RES
    wide = (x0 - m, y0 - m, x1 + m, y1 + m)
    z = far_relief(wide, (h + 2 * pad, w + 2 * pad), from_origin(wide[0], wide[3], RES, RES))
    near_relief(z, os.path.join(folder, "mnt"), mnt["tiles"], wide[0], wide[3])
    print(f"relief {z.shape}, {time.time() - t0:.0f} s", flush=True)
    numba.set_num_threads(min(THREADS, numba.get_num_threads()))
    out = horizons(z, pad, h, w, dist, N_AZIMUTHS, HORIZON_STEP_DEG)
    print(f"horizons, {time.time() - t0:.0f} s", flush=True)
    path = os.path.join(folder, HORIZON_FILE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with rasterio.open(path + ".tmp", "w", driver="GTiff", width=w, height=h, count=N_AZIMUTHS, dtype="uint8",
                       crs="EPSG:2154", transform=from_origin(x0, y1, RES, RES), tiled=True, blockxsize=128,
                       blockysize=128, interleave="pixel", compress="DEFLATE", predictor=2, num_threads=THREADS) as ds:
        ds.write(np.moveaxis(out, 2, 0))
    os.replace(path + ".tmp", path)
    _edition.write_component(a.version, "horizon", {
        "sources": {"IGN LiDAR HD": "MNT de l'edition", "Copernicus GLO-30": "au-dela du perimetre"},
        "licence": "Licence Ouverte 2.0 (IGN), Copernicus DEM (ESA, Airbus)",
        "bbox_l93": [x0, y0, x1, y1], "resolution_m": RES, "azimuths": N_AZIMUTHS,
        "step_deg": HORIZON_STEP_DEG, "reach_m": REACH_M}, [HORIZON_FILE])
    print(f"{os.path.getsize(path) / 1e6:.0f} Mo, {time.time() - t0:.0f} s -> {path}")


if __name__ == "__main__":
    main()
