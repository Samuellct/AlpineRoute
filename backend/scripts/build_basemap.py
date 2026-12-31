# fond de carte vectoriel, map/basemap.pmtiles : les voies viennent du meme PBF date que le calcul
# usage : conda run -n alpineroute python backend/scripts/build_basemap.py <alps-AAMMJJ.osm.pbf> --version 2026-12-29 --planetiler planetiler.jar [--bounds o,s,e,n --out essai.pmtiles]
# planetiler 0.12.0 (github.com/onthegomap/planetiler, empreinte ci-dessous), java 21 ou plus

import argparse
import os
import shutil
import subprocess
import tempfile
import time

import _edition
import _map
import geopandas as gpd
import numpy as np
import shapely
from build_osm import pbf_date, run_osmium
from osgeo import gdal, ogr, osr
from rasterio.warp import transform_bounds
from scipy.ndimage import gaussian_filter

from alpineroute.dem import edition

gdal.UseExceptions()
PLANETILER_SHA256 = "ac28bc89eeca0067519fcb98996a6b4ed662e1c0cd3afdb2952e7174c19f6352"
CONTOUR_M = 10
GRID_M = 5             # le MNT a 1 m donnerait des courbes en dents de scie
SMOOTH_M = 6
SCHEMA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "basemap.yml")


def contours(glaciers, path):
    """Courbes du MNT de l'edition, coupees au bord des glaciers (ice = 1 dessus)."""
    x0, y0, x1, y1 = edition.component("mnt")["bbox_l93"]
    t = edition.read_terrain({"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1}, GRID_M)
    dem = gaussian_filter(t["dem"], SMOOTH_M / GRID_M)
    dem[t["dem"] < -100] = -9999
    ds = gdal.GetDriverByName("MEM").Create("", dem.shape[1], dem.shape[0], 1, gdal.GDT_Float32)
    ds.SetGeoTransform((x0, GRID_M, 0, y1, 0, -GRID_M))
    band = ds.GetRasterBand(1)
    band.WriteArray(dem)
    band.SetNoDataValue(-9999)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(2154)
    raw = os.path.join(os.path.dirname(path), "raw.gpkg")
    out = ogr.GetDriverByName("GPKG").CreateDataSource(raw)
    layer = out.CreateLayer("contours", srs, ogr.wkbLineString)
    layer.CreateField(ogr.FieldDefn("ele", ogr.OFTReal))
    layer.StartTransaction()
    gdal.ContourGenerateEx(band, layer, options=[f"LEVEL_INTERVAL={CONTOUR_M}", "ELEV_FIELD=0", "NODATA=-9999"])
    layer.CommitTransaction()
    del layer, out
    lines = gpd.read_file(raw)
    lines["ele"] = lines["ele"].round().astype(int)
    lines = lines[lines.length > 60]
    ice = glaciers[glaciers.intersects(shapely.box(x0, y0, x1, y1))].union_all()
    shapely.prepare(ice)
    geoms = lines.geometry.values
    touch = shapely.intersects(ice, geoms)
    inside = shapely.contains(ice, geoms)
    cut = touch & ~inside
    parts = [(geoms[~touch], lines["ele"].values[~touch], 0), (geoms[inside], lines["ele"].values[inside], 1),
             (shapely.intersection(geoms[cut], ice), lines["ele"].values[cut], 1),
             (shapely.difference(geoms[cut], ice), lines["ele"].values[cut], 0)]
    made = gpd.GeoDataFrame({"ele": np.concatenate([p[1] for p in parts]),
                             "ice": np.concatenate([np.full(len(p[0]), p[2]) for p in parts])},
                            geometry=np.concatenate([p[0] for p in parts]), crs=2154).explode(ignore_index=True)
    made = made[made.geom_type == "LineString"]
    made.to_file(path, layer="contours", driver="GPKG")
    os.remove(raw)
    return len(made)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pbf")
    ap.add_argument("--version", required=True)
    ap.add_argument("--planetiler", required=True, help="planetiler.jar")
    ap.add_argument("--bounds", help="essai : ouest,sud,est,nord")
    ap.add_argument("--out", help="essai : ecrit ici, sans manifeste")
    ap.add_argument("--work", help="dossier de travail garde d'un essai a l'autre : ce qui y est n'est pas refait")
    a = ap.parse_args()
    if bool(a.bounds) != bool(a.out):
        ap.error("--bounds et --out vont ensemble")
    if edition.version() != a.version:
        raise SystemExit(f"edition active : {edition.version()}, pas {a.version}")
    if edition.component("osm")["source_pbf"] != os.path.basename(a.pbf):
        raise SystemExit(f"le calcul vient de {edition.component('osm')['source_pbf']}, pas de ce fichier")
    if _edition.sha256(a.planetiler) != PLANETILER_SHA256:
        raise SystemExit("planetiler : ce n'est pas la version attendue")
    java = shutil.which("java") or "java"
    t0 = time.time()
    folder = _map.map_dir(a.version)
    out = a.out or os.path.join(folder, "basemap.pmtiles")
    bounds = a.bounds or ",".join(map(str, _map.BBOX))
    with tempfile.TemporaryDirectory(dir=folder) as made:
        tmp = a.work or made
        os.makedirs(tmp, exist_ok=True)
        osm, ice, lines = (os.path.join(tmp, n) for n in ("map.osm.pbf", "glaciers.gpkg", "contours.gpkg"))
        if not os.path.exists(osm):
            run_osmium("extract", a.pbf, "--bbox", bounds, "--strategy", "smart", "-o", osm)
            print(f"extrait OSM, {time.time() - t0:.0f} s", flush=True)
        if not os.path.exists(lines):
            glaciers = gpd.read_file(edition.file_path("glaciers/glaciers.fgb"))
            glaciers[["geometry"]].to_file(ice, layer="glaciers", driver="GPKG")
            print(f"{contours(glaciers, lines)} courbes, {time.time() - t0:.0f} s", flush=True)
        part = os.path.join(made, "basemap.pmtiles")
        subprocess.run([java, "-Xmx6g", "-jar", os.path.abspath(a.planetiler), SCHEMA, f"--osm_path={osm}", f"--glaciers_path={ice}",
                        f"--contours_path={lines}", f"--bounds={bounds}", "--maxzoom=14", "--threads=8", f"--tmpdir={made}/pl",
                        f"--output={part}", "--force"], check=True, cwd=made)
        shutil.move(part, out)       # out peut etre sur un autre disque
    if not a.out:
        mnt = edition.component("mnt")
        _map.write_block(a.version, "basemap", {
            "bounds": list(_map.BBOX), "fine_bounds": [round(v, 5) for v in transform_bounds(2154, 4326, *mnt["bbox_l93"])],
            "sources": {"OpenStreetMap": os.path.basename(a.pbf), "IGN": "glaciers BD TOPO, courbes de niveau du LiDAR HD", "RGI 7.0": "glaciers hors de France"},
            "licence": "ODbL, OpenStreetMap contributors ; Licence Ouverte 2.0 (IGN)", "date": pbf_date(a.pbf)[:10]})
    print(f"{os.path.getsize(out) / 1e6:.0f} Mo en {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
