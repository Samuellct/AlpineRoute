# liste des via ferrata (ids de ways osm) tiree du PBF du moteur Valhalla
# a relancer a chaque nouveau PBF / rebuild des tuiles
# usage : conda run -n alpineroute python backend/scripts/extract_via_ferrata.py <fichier.osm.pbf> [sortie.json]
# besoin de pyosmium (conda-forge), seulement ici, pas dans l'image docker

import json
import os
import sys
import time

import osmium

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from alpineroute.config import VIA_FERRATA_IDS_PATH  # noqa: E402


def extract(pbf_path):
    ids = []
    fp = osmium.FileProcessor(pbf_path)\
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))\
        .with_filter(osmium.filter.KeyFilter("highway", "via_ferrata_scale"))
    for w in fp:
        if w.tags.get("highway") == "via_ferrata" or "via_ferrata_scale" in w.tags:
            ids.append(w.id)
    return sorted(set(ids))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: extract_via_ferrata.py <fichier.osm.pbf> [sortie.json]")
    pbf = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else VIA_FERRATA_IDS_PATH
    t0 = time.time()
    ids = extract(pbf)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "source_pbf": os.path.basename(pbf),
            "pbf_mtime": time.strftime("%Y-%m-%d", time.gmtime(os.path.getmtime(pbf))),
            "n_ways": len(ids),
            "way_ids": ids,
        }, f)
    print(f"{len(ids)} via ferrata -> {out} ({time.time() - t0:.0f} s)")
