# contours glaciaires de l'edition : BD TOPO en France, RGI 7.0 au-dela de la frontiere
# usage : conda run -n alpineroute python backend/scripts/build_glaciers.py --version 2026-12-24
# (la BD TOPO deborde en italie et en suisse mais avec de vieux contours BDCarto, on les laisse)

import argparse
import os

import _bdtopo
import _edition
import geopandas as gpd
import pandas as pd
from shapely.geometry import MultiPolygon

from alpineroute.cost.glacier import find_rgi_shapefiles

ALPS_L93 = (860000, 6290000, 1090000, 6620000)
DEPS = ("01", "04", "05", "06", "26", "38", "73", "74")
BBOX = (4.0, 43.0, 17.5, 49.0)      # region RGI 11, arc alpin entier


def polygons(gdf):
    """Que du surfacique : le decoupage laisse parfois des lignes sur la frontiere."""
    g = gdf.set_geometry(gdf.geometry.force_2d()).explode(index_parts=False)
    return g[g.geom_type == "Polygon"].reset_index(drop=True)


def merge(bdtopo, rgi, france):
    fr = gpd.clip(bdtopo, france)
    names = fr.reindex(columns=["cpx_toponyme_de_plan_d_eau", "date_modification", "date_creation"])
    # jamais retouche depuis sa creation -> date_modification vide
    dates = names["date_modification"].fillna(names["date_creation"]).fillna("").astype(str).str[:10]
    fr = gpd.GeoDataFrame({"source": "BD TOPO", "date": dates,
                           "nom": names["cpx_toponyme_de_plan_d_eau"].fillna("").astype(str)},
                          geometry=fr.geometry)
    out = rgi.overlay(gpd.GeoDataFrame(geometry=[france], crs=rgi.crs), how="difference")
    out = gpd.GeoDataFrame({"source": "RGI 7.0", "nom": out["glac_name"].fillna(""),
                            "date": out["src_date"].astype(str).str[:10]}, geometry=out.geometry)
    return polygons(pd.concat([fr, out], ignore_index=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    a = ap.parse_args()
    codes = ",".join(f"'{d}'" for d in DEPS)
    deps = _bdtopo.fetch("departement", f"code_insee IN ({codes})")
    if len(deps) != len(DEPS):
        raise SystemExit(f"{len(deps)} departements sur {len(DEPS)}")
    bd = _bdtopo.fetch("surface_hydrographique",
                       f"nature='Glacier, névé' AND {_bdtopo.bbox_cql(*ALPS_L93)}")
    rgi = gpd.read_file(find_rgi_shapefiles()[0]).to_crs("EPSG:2154")
    rgi["geometry"] = rgi.geometry.make_valid()
    france = deps.union_all()
    if not isinstance(france, MultiPolygon):
        france = MultiPolygon([france])
    gdf = merge(bd, rgi, france)
    out = os.path.join(_edition.version_dir(a.version), "glaciers")
    os.makedirs(out, exist_ok=True)
    gdf.to_file(os.path.join(out, "glaciers.fgb"), driver="FlatGeobuf")
    meta = {"bbox_wgs84": list(BBOX), "sources": {}}
    for src, lic in (("BD TOPO", "Licence Ouverte 2.0, IGN"), ("RGI 7.0", "CC BY 4.0")):
        g = gdf[gdf["source"] == src]
        meta["sources"][src] = {"n": len(g), "km2": round(g.area.sum() / 1e6, 2), "licence": lic,
                                "date_min_mediane_max": [sorted(g["date"])[i] for i in (0, len(g) // 2, -1)]}
    _edition.write_component(a.version, "glaciers", meta, ["glaciers/glaciers.fgb"])
    print(meta["sources"])


if __name__ == "__main__":
    main()
