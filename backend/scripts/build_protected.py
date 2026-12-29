# espaces proteges de l'edition : contours officiels + regle de circulation a pied, espace par espace
# usage : conda run -n alpineroute python backend/scripts/build_protected.py --version 2026-12-29 --n2000 <zip du MASE>
# regles relues a la main dans les textes (protected_rules.json), a verifier a chaque nouvelle edition
# zip : https://download.mase.gov.it/Natura2000/ (dossier de la derniere transmission, sic_zps_ita_32_tuttiicampi.zip)

import argparse
import json
import os
import zipfile

import _bdtopo
import _edition
import geopandas as gpd
import pandas as pd

RULES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "protected_rules.json")
NO_RULE = ("Site Natura 2000", "Site acquis ou assimilé des conservatoires d'espaces naturels")
# lus aussi, rien sur les pietons : chalet de la Princesse (vehicules et chiens)
READ_NO_LIMIT = {"FR3800786"}


def attach(outlines, rules):
    """Contours (id, geometry) + regles -> couche de l'edition. Une reserve ou un arrete sans regle ecrite arrete tout."""
    known = {r["id"]: r for r in rules}
    new = sorted(set(outlines["id"]) - set(known) - READ_NO_LIMIT)
    if new:
        raise SystemExit(f"espace sans regle relue : {new}, completer protected_rules.json")
    kept = outlines[outlines["id"].isin(known)].dissolve("id").reset_index()[["id", "geometry"]]
    return kept.merge(pd.DataFrame(rules), on="id")


def french(bbox):
    gdf = _bdtopo.fetch("parc_ou_reserve", _bdtopo.bbox_cql(*bbox))
    gdf = gdf[~gdf["nature"].isin(NO_RULE)]
    return gdf.assign(id=gdf["identifiants_sources"].str.extract(r"(FR\d+)", expand=False))[["id", "geometry"]]


def italian(path, bbox, ids):
    shp = next(n for n in zipfile.ZipFile(path).namelist() if n.lower().endswith(".shp"))
    gdf = gpd.read_file(f"/vsizip/{os.path.abspath(path)}/{shp}".replace("\\", "/")).to_crs("EPSG:2154")
    gdf = gdf[gdf["site_code"].isin(ids)].cx[bbox[0]:bbox[2], bbox[1]:bbox[3]]
    return gdf.rename(columns={"site_code": "id"})[["id", "geometry"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--n2000", required=True)
    a = ap.parse_args()
    bbox = _edition.load_manifest(a.version)["mnt"]["bbox_l93"]
    with open(RULES, encoding="utf-8") as f:
        rules = json.load(f)
    ids = [r["id"] for r in rules["areas"]]
    both = pd.concat([french(bbox), italian(a.n2000, bbox, ids)], ignore_index=True)
    out = attach(gpd.GeoDataFrame(both, crs="EPSG:2154"), rules["areas"])
    missing = set(ids) - set(out["id"])
    if missing:
        raise SystemExit(f"contour introuvable : {sorted(missing)}")
    d = os.path.join(_edition.version_dir(a.version), "protected")
    os.makedirs(d, exist_ok=True)
    out.to_file(os.path.join(d, "areas.fgb"), driver="FlatGeobuf")
    _edition.write_component(a.version, "protected", {
        "bbox_l93": bbox, "rules_read": rules["read"],
        "sources": {"BD TOPO, parc_ou_reserve": "Licence Ouverte 2.0, IGN",
                    "Natura 2000, Ministero dell'Ambiente (MASE)": "CC BY 4.0"},
        "areas": {r["id"]: {"name": r["name"], "rule": r["rule"], "act": r["act"], "km2": round(g.area / 1e6, 1)}
                  for r, g in zip(out.drop(columns="geometry").to_dict("records"), out.geometry)}}, ["protected/areas.fgb"])
    print(out.drop(columns=["geometry", "url"]).to_string())


if __name__ == "__main__":
    main()
