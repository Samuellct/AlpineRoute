# mise en forme GeoJSON d'un trace, commune aux raccords et a l'assemblage

import numpy as np

from alpineroute.routing.pathfinding import cells
from alpineroute.config import MAX_ROUTE_POINTS_API
from alpineroute.routing.hybrid import thin_origins, valhalla_to_geojson_feature
from alpineroute.routing.profile import summarize as summarize_violations
from alpineroute.utils import compute_path_stats, reproject_to_wgs84


def _out_of_profile_feature(free, free_viol, route_index):
    f = valhalla_to_geojson_feature(free, route_index=route_index)
    props = f["properties"]
    props["is_optimal"] = False
    props["out_of_profile"] = summarize_violations(free_viol)
    return f


def _build_route_feature(path_coords, dem, transform, glacier_mask,
                         resolution, route_index=0, path_cost=0, origins=None):
    """Construit un GeoJSON Feature + stats pour un trajet.
    Retourne (feature_dict, stats_dict)."""
    stats, arrays = compute_path_stats(
        path_coords, dem, transform, glacier_mask)

    # reprojection WGS84
    l93_coords = np.column_stack([arrays["x_l93"], arrays["y_l93"]])
    wgs84 = reproject_to_wgs84(l93_coords)

    lons, lats = wgs84[:, 0], wgs84[:, 1]
    elevations = arrays["elevations"]

    # sous-echantillonnage si trop de points
    n = len(lons)
    if n > MAX_ROUTE_POINTS_API:
        step = max(1, n // MAX_ROUTE_POINTS_API)
        idx = np.arange(0, n, step)
        if idx[-1] != n - 1:
            idx = np.append(idx, n - 1)
        lons, lats, elevations = lons[idx], lats[idx], elevations[idx]
        origins = origins and thin_origins(origins, idx.tolist())

    coordinates = [
        [round(float(lo), 6), round(float(la), 6),
         None if np.isnan(el) else round(float(el), 1)]
        for lo, la, el in zip(lons, lats, elevations)
    ]

    feature = {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coordinates},
        "properties": {
            "route_index": route_index,
            "is_optimal": route_index == 0,
            "distance_km": round(stats["dist_2d_m"] / 1000, 2),
            "dplus_m": round(stats["dplus"]),
            "dminus_m": round(stats["dminus"]),
            "time_tobler_h": round(stats["time_tobler_h"], 1),
            "glacier_pct": round(stats["glacier_pct"], 1),
            "cost_total": round(path_cost, 2),
            "n_points": len(coordinates),
            "resolution_m": resolution,
            "origins": origins or ["offtrail"] * len(coordinates),
        },
    }

    return feature, stats


def _path_origins(path, terrain):
    """Origine de chaque cellule du chemin : le sentier qui l'a ouverte, sinon hors sentier."""
    r, c = cells(path).T
    kinds = np.full(len(path), "offtrail", dtype=object)
    for mask, kind in ((terrain.on_trail, "osm"), (terrain.segment_cells, "gpx"), (terrain.ferrata, "via_ferrata")):
        if mask is not None:
            kinds[mask[r, c]] = kind
    return kinds.tolist()


def _route_is_usable(route):
    if not route:
        return False
    coords = route.get("geometry", {}).get("coordinates") or []
    return len(coords) >= 2 and route.get("properties", {}).get("distance_km", 0) > 0


def _line(vr):
    z = vr.get("elevations") or [None] * len(vr["coords"])
    return [[lo, la, h] for (la, lo), h in zip(vr["coords"], z)]
