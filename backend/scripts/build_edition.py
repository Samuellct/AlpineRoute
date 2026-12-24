# MNT de l'edition : dalles Lidar HD 0,5 m de l'IGN -> tuiles 1 km a 1 m (altitude, pente lissee, exposition)
# usage : conda run -n alpineroute python backend/scripts/build_edition.py --version 2026-12-24
#         ... --check : liste les dalles reeditees par l'IGN depuis la construction
# relancable : une tuile deja ecrite n'est pas refaite

import argparse
import concurrent.futures as cf
import os
import sys
import time

import _edition
import numpy as np
import rasterio
from rasterio.transform import from_origin

from alpineroute.config import NODATA_VALUE, SLOPE_SMOOTH_M
from alpineroute.dem import download, edition
from alpineroute.dem.terrain import SMOOTH_TRUNCATE, compute_slope_aspect
from alpineroute.utils import wgs84_to_l93

# mont-blanc francais (ouest, sud, est, nord)
PERIMETER = (6.65, 45.70, 7.05, 45.98)
RAW = 2000          # px d'une dalle a 0,5 m
MARGIN = int(SLOPE_SMOOTH_M * SMOOTH_TRUNCATE) + 2   # portee du lissage + Horn, pour des tuiles sans couture
WORKERS = 4         # la Geoplateforme bannit sans prevenir, on reste poli


def perimeter_l93():
    w, s, e, n = PERIMETER
    x0, y0 = wgs84_to_l93(w, s)
    x1, y1 = wgs84_to_l93(e, n)
    return {"xmin": int(x0 // 1000) * 1000, "ymin": int(y0 // 1000) * 1000,
            "xmax": -int(-x1 // 1000) * 1000, "ymax": -int(-y1 // 1000) * 1000}


def to_1m(raw, east, south, corner):
    """0,5 m -> 1 m. Les dalles IGN sont decalees d'un demi-pixel (centres sur les metres ronds) :
    une cellule de 1 m prend 3 px par axe (1/4, 1/2, 1/4), dont un chez la voisine est / sud."""
    a = np.full((RAW + 1, RAW + 1), np.nan, np.float64)
    a[:RAW, :RAW] = raw
    if east is not None:
        a[:RAW, RAW] = east[:, 0]
    if south is not None:
        a[RAW, :RAW] = south[0]
    if corner is not None:
        a[RAW, RAW] = corner[0, 0]
    num = np.zeros((RAW // 2, RAW // 2))
    den = np.zeros_like(num)
    for i, wi in enumerate((0.25, 0.5, 0.25)):
        for j, wj in enumerate((0.25, 0.5, 0.25)):
            v = a[i:i + RAW - 1:2, j:j + RAW - 1:2]
            ok = np.isfinite(v)
            num += np.where(ok, v, 0.0) * wi * wj
            den += ok * wi * wj
    return np.where(den >= 0.25, num / np.maximum(den, 1e-9), NODATA_VALUE).astype(np.float32)


def read_raw(path):
    if path is None:
        return None
    with rasterio.open(path) as ds:
        a = ds.read(1).astype(np.float32)
    if a.shape != (RAW, RAW):
        raise SystemExit(f"dalle inattendue {a.shape}: {path}")
    a[(a < -100) | (a > 5000)] = np.nan
    return a


def write_tif(path, arr, key, nodata, **opts):
    x, y = (int(v) * 1000 for v in key.split("-"))
    tmp = path + ".tmp"
    with rasterio.open(tmp, "w", driver="COG", width=arr.shape[1], height=arr.shape[0], count=1,
                       dtype=arr.dtype, crs="EPSG:2154", transform=from_origin(x, y, 1, 1),
                       nodata=nodata, blocksize=512, overviews="NONE", **opts) as ds:
        ds.write(arr, 1)
    os.replace(tmp, path)


def _key(x, y):
    return f"{x:04d}-{y:04d}"


def build_dem(feats, out, raw_dir):
    """Rangee par rangee du nord au sud : seules deux rangees de dalles brutes restent sur le disque."""
    rows = sorted({int(k[5:]) for k in feats}, reverse=True)
    done = lambda k: os.path.exists(os.path.join(out, f"{k}_dem.tif"))  # noqa: E731
    raws = {}

    def fetch(y):
        keys = [k for k in feats if int(k[5:]) == y and k not in raws]
        with cf.ThreadPoolExecutor(WORKERS) as ex:
            for k, p in zip(keys, ex.map(lambda k: download.download_tile(feats[k], raw_dir, 0.5), keys)):
                if p is None:
                    raise SystemExit(f"dalle {k} non telechargee, relancer")
                raws[k] = p

    for n, y in enumerate(rows, 1):
        todo = [k for k in feats if int(k[5:]) == y and not done(k)]
        if todo:
            fetch(y)
            if y - 1 in rows:
                fetch(y - 1)

            def one(k):
                x = int(k[:4])
                arr = to_1m(*(read_raw(raws.get(_key(x + dx, y - dy))) for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))))
                write_tif(os.path.join(out, f"{k}_dem.tif"), arr, k, NODATA_VALUE,
                          compress="LERC_DEFLATE", max_z_error=0.01)
            with cf.ThreadPoolExecutor(WORKERS) as ex:
                list(ex.map(one, todo))
        for k in [k for k in raws if int(k[5:]) >= y]:
            os.remove(raws.pop(k))
        print(f"altitude {n}/{len(rows)}", flush=True)


def build_slope(keys, out):
    have = set(keys)

    def one(k):
        paths = [os.path.join(out, f"{k}_{n}.tif") for n in ("slope", "aspect")]
        if all(map(os.path.exists, paths)):
            return
        x, y = int(k[:4]), int(k[5:])
        m = MARGIN
        z = np.full((1000 + 2 * m, 1000 + 2 * m), NODATA_VALUE, np.float32)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nk = _key(x + dx, y - dy)
                if nk not in have:
                    continue
                with rasterio.open(os.path.join(out, f"{nk}_dem.tif")) as ds:
                    a = ds.read(1)
                r0, c0 = m + dy * 1000, m + dx * 1000
                rs, cs = max(r0, 0), max(c0, 0)
                re, ce = min(r0 + 1000, z.shape[0]), min(c0 + 1000, z.shape[1])
                z[rs:re, cs:ce] = a[rs - r0:re - r0, cs - c0:ce - c0]
        slope, aspect = (v[m:-m, m:-m] for v in compute_slope_aspect(z, 1.0))
        opts = dict(compress="DEFLATE", predictor="YES", level=9)
        write_tif(paths[1], edition.encode_aspect(aspect, slope), k, edition.U8_NODATA, **opts)
        write_tif(paths[0], edition.encode_slope(slope), k, edition.U8_NODATA, **opts)

    with cf.ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, keys))


def check(version):
    """Dalles reeditees, apparues ou disparues cote IGN."""
    block = _edition.load_manifest(version).get("mnt")
    if block is None:
        sys.exit("pas de MNT dans cette edition")
    old = block["tiles"]
    x0, y0, x1, y1 = block["bbox_l93"]
    now = {f["properties"]["coordonnees_nw"]: f["properties"]["date_edition"] for f in
           download.discover_tiles({"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1})}
    diff = [(k, old.get(k), now.get(k)) for k in sorted(set(old) | set(now)) if old.get(k) != now.get(k)]
    for k, a, b in diff:
        print(k, a or "absente", "->", b or "absente")
    print(f"{len(diff)} dalle(s) changee(s) sur {len(old)}")
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int, help="essai sur n dalles, sans manifeste")
    ap.add_argument("--raw-dir", required=False, help="dalles brutes temporaires (2 Go au plus)")
    a = ap.parse_args()
    if a.check:
        sys.exit(1 if check(a.version) else 0)
    t0 = time.time()
    bbox = perimeter_l93()
    feats = {f["properties"]["coordonnees_nw"]: f for f in download.discover_tiles(bbox)}
    if a.limit:
        # bloc compact au centre, pour avoir de vraies voisines
        cx, cy = (bbox["xmin"] + bbox["xmax"]) / 2000, (bbox["ymin"] + bbox["ymax"]) / 2000
        near = sorted(feats, key=lambda k: max(abs(int(k[:4]) + .5 - cx), abs(int(k[5:]) - .5 - cy)))
        feats = {k: feats[k] for k in near[:a.limit]}
    print(f"{len(feats)} dalles, emprise {bbox}", flush=True)
    out = os.path.join(_edition.version_dir(a.version), "mnt")
    raw_dir = a.raw_dir or os.path.join(_edition.version_dir(a.version), "raw_tmp")
    os.makedirs(out, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    build_dem(feats, out, raw_dir)
    print(f"altitudes : {time.time() - t0:.0f} s", flush=True)
    build_slope(sorted(feats), out)
    files = [f"mnt/{k}_{n}.tif" for k in feats for n in ("dem", "slope", "aspect")]
    for n in ("dem", "slope", "aspect"):
        print(n, round(sum(os.path.getsize(os.path.join(out, f"{k}_{n}.tif")) for k in feats) / 1e6, 1), "Mo")
    if not a.limit:
        dates = {k: f["properties"]["date_edition"] for k, f in sorted(feats.items())}
        _edition.write_component(a.version, "mnt", {
            "source": "IGN LiDAR HD MNT 0,5 m, moyenne a 1 m", "licence": "Licence Ouverte 2.0, IGN",
            "bbox_l93": [bbox[n] for n in ("xmin", "ymin", "xmax", "ymax")],
            "resolution_m": 1, "slope_smooth_m": SLOPE_SMOOTH_M,
            "date_edition": [min(dates.values()), max(dates.values())], "tiles": dates}, files)
    if not os.listdir(raw_dir):
        os.rmdir(raw_dir)
    print(f"{time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
