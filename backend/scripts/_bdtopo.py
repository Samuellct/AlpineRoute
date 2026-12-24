# lecture paginee d'une couche BD TOPO par le WFS de la Geoplateforme

import geopandas as gpd
import httpx

import _edition  # noqa: F401  (pose sys.path)
from alpineroute.config import WFS_URL
from alpineroute.http_client import HEADERS

PAGE = 1000


def fetch(layer, cql):
    """Toutes les entites de BDTOPO_V3:<layer> qui passent le filtre CQL, en L93.
    Tri impose : sans lui la pagination peut rendre deux fois la meme entite."""
    feats = []
    with httpx.Client(timeout=120, headers=HEADERS) as client:
        while True:
            r = client.get(WFS_URL, params={
                "SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature",
                "TYPENAMES": f"BDTOPO_V3:{layer}", "OUTPUTFORMAT": "application/json",
                "SRSNAME": "EPSG:2154", "SORTBY": "cleabs", "CQL_FILTER": cql,
                "COUNT": PAGE, "STARTINDEX": len(feats)})
            r.raise_for_status()
            page = r.json()
            feats += page["features"]
            if len(page["features"]) < PAGE:
                break
    total = page.get("numberMatched")
    if isinstance(total, int) and total != len({f["id"] for f in feats}):
        raise SystemExit(f"{layer}: {len(feats)} entites lues pour {total} annoncees")
    if not feats:
        return gpd.GeoDataFrame({"cleabs": []}, geometry=[], crs="EPSG:2154")
    gdf = gpd.GeoDataFrame.from_features(feats, crs="EPSG:2154")
    gdf["geometry"] = gdf.geometry.force_2d().make_valid()
    return gdf


def bbox_cql(x0, y0, x1, y1, geom="geometrie"):
    return f"BBOX({geom},{x0},{y0},{x1},{y1},'EPSG:2154')"
