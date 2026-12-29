# couches OSM de l'edition, tirees du meme PBF date que les tuiles Valhalla
# usage : conda run -n alpineroute python backend/scripts/build_osm.py <alps-AAMMJJ.osm.pbf> --version 2026-12-24
# osmium-tool et pyosmium (conda-forge) servent ici seulement, pas dans l'image docker

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time

import _edition
import geopandas as gpd
import osmium
import shapely

# alpes francaises + bordure IT/CH (ouest, sud, est, nord)
BBOX = (5.3, 43.6, 8.0, 46.6)

TRAIL_HW = {"path", "footway", "track", "steps", "bridleway", "service", "residential", "tertiary",
            "secondary", "unclassified", "living_street", "via_ferrata", "primary", "primary_link", "secondary_link",
            "tertiary_link", "pedestrian", "cycleway", "ladder", "corridor", "road"}
MOTOR_HW = {"motorway", "motorway_link", "trunk", "trunk_link"}
WATER = {"river", "stream", "canal"}
TRAIL_TAGS = ["highway", "surface", "tracktype", "sac_scale", "foot", "access", "tunnel"]
BARRIER_TAGS = ["waterway", "highway", "bridge", "ford", "natural"]
FILTERS = ["w/highway=" + ",".join(sorted(TRAIL_HW | MOTOR_HW)), "w/via_ferrata_scale",
           "w/waterway=" + ",".join(sorted(WATER)), "w/bridge=yes", "w/ford=yes", "w/natural=cliff"]


def run_osmium(*args):
    exe = shutil.which("osmium")
    if exe is None:
        raise SystemExit("osmium introuvable (conda-forge : osmium-tool)")
    # argv[0] en dur : osmium lit son propre nom et refuse "osmium.EXE"
    subprocess.run(["osmium", *args, "--overwrite", "--no-progress"], executable=exe, check=True)


def pbf_date(path):
    r = osmium.io.Reader(path, osmium.osm.osm_entity_bits.NOTHING)
    ts = r.header().get("osmosis_replication_timestamp") or r.header().get("timestamp")
    r.close()
    return ts


def via_ferrata_ids(path):
    fp = osmium.FileProcessor(path).with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))\
        .with_filter(osmium.filter.KeyFilter("highway", "via_ferrata_scale"))
    return sorted({w.id for w in fp
                   if w.tags.get("highway") == "via_ferrata" or "via_ferrata_scale" in w.tags})


def underground(tags):
    """Tunnel, galerie, ruisseau buse : pas d'obstacle en surface. Le tunnel du mont blanc coupait
    le massif en deux (trunk = mur)."""
    return tags.get("tunnel", "no") not in ("no", "building_passage", "avalanche_protector")


def read_ways(path):
    """-> (sentiers, obstacles)"""
    wkb = osmium.geom.WKBFactory()
    trails, barriers = [], []
    for w in osmium.FileProcessor(path).with_locations().with_filter(
            osmium.filter.EntityFilter(osmium.osm.WAY)):
        t = w.tags
        hw = t.get("highway", "")
        is_trail = hw in TRAIL_HW
        is_barrier = (t.get("waterway") in WATER or hw in MOTOR_HW or t.get("bridge") == "yes"
                      or t.get("ford") == "yes" or t.get("natural") == "cliff")
        if underground(t):
            is_barrier = False      # un passage sous une route reste un sentier, mais ne fait jamais un mur
        if not (is_trail or is_barrier):
            continue
        try:
            g = wkb.create_linestring(w)
        except (RuntimeError, osmium.InvalidLocationError):
            continue   # way reduit a un point ou noeud absent
        if is_trail:
            trails.append((g, *(t.get(k, "") for k in TRAIL_TAGS)))
        if is_barrier:
            barriers.append((g, *(t.get(k, "") for k in BARRIER_TAGS)))
    return trails, barriers


def to_gdf(rows, tags):
    cols = list(zip(*rows)) if rows else [()] * (len(tags) + 1)
    geom = shapely.from_wkb(list(cols[0]))
    return gpd.GeoDataFrame({k: list(v) for k, v in zip(tags, cols[1:])},
                            geometry=geom, crs="EPSG:4326").to_crs("EPSG:2154")


def build(pbf, out_dir, bbox=BBOX):
    """Ecrit trails.fgb, barriers.fgb et via_ferrata_ids.json. -> compte par couche"""
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        cut, small = os.path.join(tmp, "cut.osm.pbf"), os.path.join(tmp, "small.osm.pbf")
        # filtre d'abord : le decoupage passe ensuite sur un fichier 5 a 10x plus petit
        run_osmium("tags-filter", pbf, *FILTERS, "-o", cut)
        run_osmium("extract", cut, "--bbox", ",".join(map(str, bbox)), "--strategy", "complete_ways",
                   "-o", small)
        trails, barriers = read_ways(small)
        # avant decoupage : Valhalla couvre toutes les alpes du PBF, pas juste BBOX
        vf = via_ferrata_ids(cut)
    for name, rows, tags in (("trails", trails, TRAIL_TAGS), ("barriers", barriers, BARRIER_TAGS)):
        # FlatGeobuf : index spatial dans le fichier, lisible sur un montage en lecture seule
        to_gdf(rows, tags).to_file(os.path.join(out_dir, f"{name}.fgb"), driver="FlatGeobuf")
    with open(os.path.join(out_dir, "via_ferrata_ids.json"), "w", encoding="utf-8") as f:
        json.dump({"source_pbf": os.path.basename(pbf), "n_ways": len(vf), "way_ids": vf}, f)
    return {"trails": len(trails), "barriers": len(barriers), "via_ferrata": len(vf),
            "cliffs": sum(r[-1] == "cliff" for r in barriers)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pbf")
    ap.add_argument("--version", help="dossier de l'edition")
    ap.add_argument("--out", help="essai : ecrit ici, sans manifeste")
    a = ap.parse_args()
    if bool(a.version) == bool(a.out):
        ap.error("--version ou --out")
    t0 = time.time()
    out = a.out or os.path.join(_edition.version_dir(a.version), "osm")
    counts = build(a.pbf, out)
    if a.version:
        _edition.write_component(
            a.version, "osm",
            {"source_pbf": os.path.basename(a.pbf), "date_osm": pbf_date(a.pbf),
             "bbox_wgs84": list(BBOX), "counts": counts, "licence": "ODbL, OpenStreetMap contributors"},
            ["osm/trails.fgb", "osm/barriers.fgb", "osm/via_ferrata_ids.json"])
    print(counts, f"{time.time() - t0:.0f} s -> {out}")
