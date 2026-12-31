# relief de la vue 3D : le MNT de l'edition, et Copernicus a 30 m autour. Un seul fichier, map/relief.pmtiles
# usage : conda run -n alpineroute python backend/scripts/build_relief.py --version 2026-12-29 [--sample]
# --sample : 4 km de cote, pour estimer la taille, rien n'est ecrit

import argparse
import io
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import _edition
import _map
import _pmtiles
import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds

from alpineroute.config import DEM_CACHE_DIR, NODATA_VALUE
from alpineroute.dem import edition
from alpineroute.dem.download import download_copernicus_tile

SIZE = 512
# 1,7 m par pixel a 46 deg au zoom 15, 27 m au zoom 11 : la finesse de chaque source
Z_FINE, Z_COARSE, Z_MIN = 15, 11, 5
BLEND_M = 300          # du Lidar a Copernicus au bord du massif, sans marche
WORKERS = 6
C = math.pi * 6378137
STEP = 0.1             # m, codage "mapbox"


def tile_of(lon, lat, z):
    n = 2 ** z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def tile_range(b, z):
    """Tuiles qui touchent l'emprise : x0, y0, x1, y1, fin exclue."""
    x0, y0 = tile_of(b[0], b[3], z)
    x1, y1 = tile_of(b[2], b[1], z)
    return math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)


def merc(r, z):
    """Bornes EPSG:3857 d'une plage de tuiles."""
    w = 2 * C / 2 ** z
    return -C + r[0] * w, C - r[3] * w, -C + r[2] * w, C - r[1] * w


def shape_of(r):
    return (r[3] - r[1]) * SIZE, (r[2] - r[0]) * SIZE


def copernicus(r, z):
    """Relief a 30 m sur une plage de tuiles, NaN ou rien n'est publie."""
    b = merc(r, z)
    shape = shape_of(r)
    tr = from_bounds(*b, shape[1], shape[0])
    w, s, e, n = transform_bounds(3857, 4326, *b)
    out = np.full(shape, np.nan, np.float32)
    for la in range(math.floor(s), math.ceil(n)):
        for lo in range(math.floor(w), math.ceil(e)):
            path = download_copernicus_tile(f"Copernicus_DSM_COG_10_N{la:02d}_00_E{lo:03d}_00_DEM",
                                            os.path.join(DEM_CACHE_DIR, "copernicus")) if _wanted(la, lo) else None
            if path is None:
                continue
            part = np.full(shape, np.nan, np.float32)
            with rasterio.open(path) as ds:
                reproject(rasterio.band(ds, 1), part, dst_transform=tr, dst_crs=3857, dst_nodata=np.nan,
                          resampling=Resampling.cubic, num_threads=2)
            out = np.where(np.isnan(out), part, out)
    return out


def _wanted(la, lo):
    b = _map.BBOX
    return math.floor(b[1]) <= la <= b[3] and math.floor(b[0]) <= lo < b[2]


def fine_block(r):
    """Lidar de l'edition sur une plage de tuiles du zoom fin, fondu dans Copernicus au bord."""
    b, shape = merc(r, Z_FINE), shape_of(r)
    tr = from_bounds(*b, shape[1], shape[0])
    out = copernicus(r, Z_FINE)
    box = edition.component("mnt")["bbox_l93"]
    x0, y0, x1, y1 = transform_bounds(3857, 2154, *b)
    bb = {"xmin": max(math.floor(x0) - 5, box[0]), "ymin": max(math.floor(y0) - 5, box[1]),
          "xmax": min(math.ceil(x1) + 5, box[2]), "ymax": min(math.ceil(y1) + 5, box[3])}
    if bb["xmin"] >= bb["xmax"] or bb["ymin"] >= bb["ymax"]:
        return out
    t = edition.read_terrain(bb, 1)
    if t is None:
        return out
    dem = t["dem"]
    h, w = dem.shape
    edge = np.minimum.outer(np.minimum(bb["ymax"] - np.arange(h) - box[1], np.arange(h) + box[3] - bb["ymax"]),
                            np.minimum(np.arange(w) + bb["xmin"] - box[0], box[2] - bb["xmin"] - np.arange(w)))
    weight = np.clip(edge / BLEND_M, 0, 1).astype(np.float32)
    lidar, share = np.full(shape, np.nan, np.float32), np.zeros(shape, np.float32)
    args = dict(src_transform=t["transform"], src_crs=2154, dst_transform=tr, dst_crs=3857, resampling=Resampling.bilinear)
    reproject(dem, lidar, src_nodata=NODATA_VALUE, dst_nodata=np.nan, **args)
    reproject(weight, share, **args)
    share = np.where(np.isnan(lidar), 0, np.where(np.isnan(out), 1, share))
    return np.where(share > 0, np.nan_to_num(lidar) * share + np.nan_to_num(out) * (1 - share), out)


def halve(a):
    """Zoom du dessus : moyenne de 2 x 2, les trous ne comptent pas."""
    q = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2)
    n = np.isfinite(q).sum(axis=(1, 3))
    return np.where(n > 0, np.nansum(q, axis=(1, 3)) / np.maximum(n, 1), np.nan).astype(np.float32)


def grow(a, r):
    """Agrandit la plage a des tuiles paires, pour pouvoir la reduire."""
    r2 = (r[0] // 2 * 2, r[1] // 2 * 2, -(-r[2] // 2) * 2, -(-r[3] // 2) * 2)
    pad = ((r[1] - r2[1]) * SIZE, (r2[3] - r[3]) * SIZE), ((r[0] - r2[0]) * SIZE, (r2[2] - r[2]) * SIZE)
    return np.pad(a, pad, constant_values=np.nan), r2


def encode(a):
    v = np.round((np.nan_to_num(a, nan=0.0) + 10000) / STEP).astype(np.uint32)
    rgb = np.stack([v >> 16 & 255, v >> 8 & 255, v & 255], -1).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "WEBP", lossless=True, quality=60, method=4, exact=True)
    return out.getvalue()


def cut(a, r, z, tiles):
    """Decoupe et encode. Une tuile trouee n'est pas ecrite : le lecteur garde celle du dessus."""
    jobs = {}
    for y in range(r[1], r[3]):
        for x in range(r[0], r[2]):
            t = a[(y - r[1]) * SIZE:(y - r[1] + 1) * SIZE, (x - r[0]) * SIZE:(x - r[0] + 1) * SIZE]
            if np.isfinite(t).all() or (z <= Z_COARSE and np.isfinite(t).any()):
                jobs[z, x, y] = t
    with ThreadPoolExecutor(WORKERS) as ex:
        tiles.update(zip(jobs, ex.map(encode, jobs.values())))


def fine_level(bounds, step=4):
    """Grille du zoom fin, calculee par blocs. Sort de l'emprise du Lidar jusqu'au bord des tuiles du zoom 12."""
    k = 2 ** (Z_FINE - Z_COARSE - 1)
    r = tuple(v * k for v in tile_range(bounds, Z_COARSE + 1))
    out = np.empty(shape_of(r), np.float32)
    blocks = [(x, y, min(x + step, r[2]), min(y + step, r[3])) for y in range(r[1], r[3], step) for x in range(r[0], r[2], step)]
    with ProcessPoolExecutor(WORKERS) as ex:
        for b, a in zip(blocks, ex.map(fine_block, blocks)):
            out[(b[1] - r[1]) * SIZE:(b[3] - r[1]) * SIZE, (b[0] - r[0]) * SIZE:(b[2] - r[0]) * SIZE] = a
    return out, r


def build(fine_bounds, bounds):
    t0, tiles, size = time.time(), {}, {}

    def told(z):
        n = [len(v) for k, v in tiles.items() if k[0] == z]
        size[z] = sum(n)
        print(f"z{z} : {len(n)} tuiles, {sum(n) / 1e6:.1f} Mo, {time.time() - t0:.0f} s", flush=True)

    a, r = fine_level(fine_bounds)
    for z in range(Z_FINE, Z_COARSE, -1):
        cut(a, r, z, tiles)
        told(z)
        a, r = grow(a, r)
        a, r = halve(a), tuple(v // 2 for v in r)
    if bounds is None:
        return tiles
    # le Lidar reduit se pose sur Copernicus, puis tout descend ensemble
    wide = tile_range(bounds, Z_COARSE)
    w = copernicus(wide, Z_COARSE)
    view = w[(r[1] - wide[1]) * SIZE:(r[3] - wide[1]) * SIZE, (r[0] - wide[0]) * SIZE:(r[2] - wide[0]) * SIZE]
    view[:] = np.where(np.isfinite(a), a, view)
    a, r = w, wide
    for z in range(Z_COARSE, Z_MIN - 1, -1):
        cut(a, r, z, tiles)
        told(z)
        a, r = grow(a, r)
        a, r = halve(a), tuple(v // 2 for v in r)
    return tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--sample", action="store_true")
    a = ap.parse_args()
    if edition.version() != a.version:
        raise SystemExit(f"edition active : {edition.version()}, pas {a.version}")
    mnt = edition.component("mnt")
    fine = transform_bounds(2154, 4326, *mnt["bbox_l93"])
    if a.sample:
        lon, lat = 6.93, 45.92      # montenvers : foret, glacier, aiguilles
        tiles = build((lon - .02, lat - .015, lon + .02, lat + .015), None)
        km2 = {z: (2 * C / 2 ** z / 1000 * math.cos(math.radians(lat))) ** 2 for z in range(Z_COARSE, Z_FINE + 1)}
        total = sum(sum(len(v) for k, v in tiles.items() if k[0] == z) / sum(k[0] == z for k in tiles) / km2[z] for z in range(Z_COARSE + 1, Z_FINE + 1))
        area = (mnt["bbox_l93"][2] - mnt["bbox_l93"][0]) * (mnt["bbox_l93"][3] - mnt["bbox_l93"][1]) / 1e6
        print(f"{total / 1e6:.3f} Mo par km2, massif ({area:.0f} km2) : {total * area / 1e6:.0f} Mo")
        return
    tiles = build(fine, _map.BBOX)
    path = os.path.join(_map.map_dir(a.version), "relief.pmtiles")
    _pmtiles.write(path, tiles, _map.BBOX, (6.87, 45.88, 12), {
        "name": "AlpineRoute relief", "encoding": "mapbox",
        "attribution": "IGN LiDAR HD, Copernicus GLO-30 (ESA, Airbus)"})
    _map.write_block(a.version, "relief", {
        "bounds": list(_map.BBOX), "fine_bounds": [round(v, 5) for v in fine], "encoding": "mapbox", "tile_size": SIZE,
        "sources": {"IGN LiDAR HD": "MNT de l'edition, 1 m", "Copernicus GLO-30": "30 m, autour du massif"},
        "licence": "Licence Ouverte 2.0 (IGN), Copernicus DEM (ESA, Airbus)", "date": mnt["date_edition"][-1][:10]})
    print(f"{len(tiles)} tuiles, {os.path.getsize(path) / 1e6:.0f} Mo -> {path}")


if __name__ == "__main__":
    main()
