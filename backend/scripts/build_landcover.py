# occupation du sol de l'edition : BD TOPO (foret, lande, lacs, bati), WorldCover pour le reste
# usage : conda run -n alpineroute python backend/scripts/build_landcover.py --version 2026-12-24
# apres build_edition.py (meme emprise)

import argparse
import datetime as dt
import os
from concurrent.futures import ThreadPoolExecutor

import _bdtopo
import _edition
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from alpineroute.cost import landcover as lc
from alpineroute.utils import l93_to_wgs84

RES = 2
VEGETATION = {
    "Bois": lc.FOREST, "Forêt fermée de feuillus": lc.FOREST, "Forêt fermée mixte": lc.FOREST,
    "Forêt fermée de conifères": lc.FOREST, "Peupleraie": lc.FOREST,
    "Forêt ouverte": lc.OPEN_FOREST, "Lande ligneuse": lc.SHRUB,
    "Verger": lc.GRASS, "Vigne": lc.GRASS, "Haie": None,
}
NOT_A_LAKE = ("Glacier, névé", "Ecoulement naturel", "Marais")
# WorldCover en france, la ou la BD TOPO ne dit rien : arbres et buissons epars = herbe,
# eau / neige / bati = cailloux (son "eau" en altitude, ce sont des eboulis)
WC_FRANCE = {10: lc.GRASS, 20: lc.GRASS, 30: lc.GRASS, 40: lc.GRASS, 90: lc.GRASS, 100: lc.GRASS,
             50: lc.MINERAL, 60: lc.MINERAL, 70: lc.MINERAL, 80: lc.MINERAL}


def worldcover_grid(x0, y0, x1, y1, shape, transform):
    lon0, lat0 = l93_to_wgs84(x0, y0)
    lon1, lat1 = l93_to_wgs84(x1, y1)
    lon2, lat2 = l93_to_wgs84(x0, y1)
    lon3, lat3 = l93_to_wgs84(x1, y0)
    pad = 0.002
    data, tr, crs = lc.load_worldcover_windowed({
        "lon_min": min(lon0, lon2) - pad, "lon_max": max(lon1, lon3) + pad,
        "lat_min": min(lat0, lat3) - pad, "lat_max": max(lat1, lat2) + pad})
    out = np.zeros(shape, np.uint8)
    reproject(data, out, src_transform=tr, src_crs=crs, dst_transform=transform,
              dst_crs="EPSG:2154", resampling=Resampling.nearest)
    return out


def compose(wc, france, vegetation, water, buildings, transform):
    """Classes de l'app. wc : codes WorldCover ; france : masque ; le reste en GeoDataFrame."""
    out = np.zeros(wc.shape, np.uint8)
    for code, cls in lc.WORLDCOVER_CLASSES.items():
        out[wc == code] = cls
    for code, cls in WC_FRANCE.items():
        out[(wc == code) & france] = cls

    unknown = set(vegetation["nature"]) - set(VEGETATION)
    if unknown:
        raise SystemExit(f"nature de vegetation inconnue: {unknown}")
    shapes = []
    # la foret fermee passe en dernier : les polygones "Bois" recouvrent parfois une lande
    for cls in (lc.GRASS, lc.SHRUB, lc.OPEN_FOREST, lc.FOREST):
        natures = [n for n, c in VEGETATION.items() if c == cls]
        shapes += [(g, cls) for g in vegetation[vegetation["nature"].isin(natures)].geometry]
    shapes += [(g, lc.BUILDING) for g in buildings.geometry]
    lakes = water[~water["nature"].isin(NOT_A_LAKE) & (water["persistance"] == "Permanent")]
    shapes += [(g, lc.LAKE) for g in lakes.geometry]
    if shapes:
        rasterize(shapes, out=out, transform=transform)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    a = ap.parse_args()
    mnt = _edition.load_manifest(a.version).get("mnt")
    if mnt is None:
        raise SystemExit("lancer build_edition.py d'abord")
    x0, y0, x1, y1 = mnt["bbox_l93"]
    shape = ((y1 - y0) // RES, (x1 - x0) // RES)
    transform = from_origin(x0, y1, RES, RES)
    cql = _bdtopo.bbox_cql(x0, y0, x1, y1)
    with ThreadPoolExecutor(3) as ex:
        veg, water, bati = ex.map(lambda n: _bdtopo.fetch(n, cql),
                                  ("zone_de_vegetation", "surface_hydrographique", "batiment"))
    dep = _bdtopo.fetch("departement", cql)
    france = rasterize([(dep.union_all(), 1)], out_shape=shape, transform=transform).astype(bool)
    arr = compose(worldcover_grid(x0, y0, x1, y1, shape, transform), france, veg, water, bati, transform)
    out = os.path.join(_edition.version_dir(a.version), "landcover")
    os.makedirs(out, exist_ok=True)
    with rasterio.open(os.path.join(out, "landcover.tif"), "w", driver="COG", width=shape[1], height=shape[0],
                       count=1, dtype="uint8", crs="EPSG:2154", transform=transform, nodata=0,
                       compress="DEFLATE", level=9, blocksize=512, overviews="NONE") as ds:
        ds.write(arr, 1)
    names = {v: k for k, v in lc.CLASS_NAMES.items()}
    share = {n: round(100 * float((arr == c).mean()), 2) for n, c in names.items()}
    _edition.write_component(a.version, "landcover", {
        "sources": {"BD TOPO V3": dt.date.today().isoformat(), "ESA WorldCover": "v200, 2021"},
        "licence": "Licence Ouverte 2.0 (IGN), CC BY 4.0 (ESA)",
        "bbox_l93": [x0, y0, x1, y1], "resolution_m": RES, "classes": lc.CLASS_NAMES, "share_pct": share},
        ["landcover/landcover.tif"])
    print(share)


if __name__ == "__main__":
    main()
