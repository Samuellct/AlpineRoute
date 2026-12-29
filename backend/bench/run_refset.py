# banc de reference : calcule chaque couple du coeur avec l'app, compare a la trace humaine
# a lancer sur le PC (valhalla du banc + MNT IGN en cache), pas en CI :
#   cd backend
#   $env:ALPINEROUTE_VALHALLA_URL = "http://localhost:8012"
#   conda run -n alpineroute python -m bench.run_refset            # -> bench/results/latest.json
#   conda run -n alpineroute python -m bench.run_refset --baseline # fige la reference
# aucune geometrie n'est ecrite, seulement des chiffres (les traces sont sous licence restrictive)

import argparse
import datetime as dt
import json
import logging
import os
import sys
import time
import traceback

import numpy as np

from bench import geo, metrics
from bench.codehash import code_hash

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

# profil par classe : rando = T4 (l'app propose T2 depuis la 2.9), alpi = glacier autorise
PROFILES = {"rando": dict(max_grade=4, glacier=False, climbing=False),
            "alpinisme": dict(max_grade=6, glacier=True, climbing=False, activity="alpinism"),
            "autre": dict(max_grade=4, glacier=False, climbing=False)}
MARGIN_M = 150.0

log = logging.getLogger("bench")


def _bbox(*arrays):
    xy = np.vstack(arrays)
    x0, y0 = np.floor(xy.min(axis=0) - MARGIN_M)
    x1, y1 = np.ceil(xy.max(axis=0) + MARGIN_M)
    b93 = {"xmin": float(x0), "ymin": float(y0), "xmax": float(x1), "ymax": float(y1)}
    (lon0, lat0), (lon1, lat1) = geo.to84(np.array([[x0, y0], [x1, y1]]))
    return b93, {"lon_min": lon0, "lat_min": lat0, "lon_max": lon1, "lat_max": lat1}


def _glacier_fn(b93, mnt):
    from alpineroute.cost.glacier import get_glacier_mask
    try:
        mask = get_glacier_mask(b93, mnt.tr, mnt.z_arr.shape)
    except Exception as e:  # RGI absent : I6 non evaluable
        log.warning("glacier indisponible: %s", e)
        return None
    if mask is None:
        return lambda xy: np.zeros(len(xy), bool)

    def f(xy):
        c, r = mnt.inv @ (xy[:, 0], xy[:, 1])
        r, c = np.floor(r).astype(int), np.floor(c).astype(int)
        ok = (r >= 0) & (r < mask.shape[0]) & (c >= 0) & (c < mask.shape[1])
        out = np.zeros(len(xy), bool)
        out[ok] = mask[r[ok], c[ok]]
        return out
    return f


def _library_without(ref_file):
    """bibliotheque GPX de l'app sans la trace de reference (leave-one-out)"""
    from alpineroute.alpine.index import load_index
    from alpineroute.routing.gpx_graph import rebuild_gpx_graph
    entries = [e for e in load_index()
               if os.path.basename(e.get("gpx_file", "")) != os.path.basename(ref_file)]
    rebuild_gpx_graph(entries)
    return len(entries)


OFF_TRAIL_M = 30.0      # le GPS d'une trace reelle s'ecarte de 15 m d'un sentier sans l'avoir quitte


def _off_trail_share(route, ref):
    """Part hors sentier OSM du trace calcule et de la trace reelle."""
    from alpineroute.routing import summary
    a, b = geo.densify(route, 5.0), geo.densify(ref, 5.0)
    trails = summary.nearby_trails(np.vstack([a, b]))
    if trails is None:
        return None
    return dict(zip(("calcul", "reel"), (round(float((summary.trail_speed(v, trails, OFF_TRAIL_M) == 0).mean()), 3)
                                         for v in (a, b))))


def run_couple(c, inject_z0=False):
    from alpineroute.api.models import RouteRequest, HikerProfile
    from alpineroute.dem.download import get_dem
    from alpineroute.pipeline import run_pipeline

    prof = PROFILES[c["classe"]]
    row = dict(id=c["id"], classe=c["classe"], profil=prof)
    row["bibliotheque"] = _library_without(c["source_file"])
    (slon, slat), (elon, elat) = c["start_lonlat"], c["end_lonlat"]
    req = RouteRequest(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon,
                       profile=HikerProfile(**prof), save=False)
    t0 = time.time()
    res = run_pipeline(req)
    row["calcul_s"] = round(time.time() - t0, 1)
    row["status"] = res.get("status")
    row["strategy"] = res.get("strategy")
    row["degraded"] = res.get("degraded_layers") or []
    row["warnings"] = [w.get("code") for w in res.get("warnings", [])]
    feat = res.get("route") or (res.get("routes") or [None])[0]
    row["hors_profil"] = res.get("route") is None
    # passages raides annonces par l'app, a part du pire cas mesure sur le relief
    raides = [p for p in feat["properties"].get("steep_passages", []) if not p["on_trail"]]
    row["passages_raides"] = dict(n=len(raides), total_m=sum(p["length_m"] for p in raides),
                                  max_m=max((p["length_m"] for p in raides), default=0),
                                  max_deg=max((p["max_deg"] for p in raides), default=0))
    coords = np.array([[p[0], p[1], np.nan if len(p) < 3 or p[2] is None else p[2]]
                       for p in feat["geometry"]["coordinates"]], float)
    xy = geo.to93(coords[:, 0], coords[:, 1])
    keep = geo.dedup(xy)
    xy, z = xy[keep], coords[keep, 2]
    if inject_z0:
        z = np.zeros_like(z)  # regression volontaire, doit faire tomber I3

    ref = geo.reference_xy(c)
    b93, bw = _bbox(xy, ref)
    mnt = geo.Mnt.from_path(get_dem(b93, resolution=1.0, bbox_wgs84=bw))
    glacier = _glacier_fn(b93, mnt)
    ev = metrics.evaluate(xy, z, feat.get("properties", {}), c, ref, mnt, glacier,
                          no_glacier=not prof["glacier"])
    row["hors_sentier"] = _off_trail_share(xy, ref)
    row.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev.items()})
    return row


def _run_all(couples, inject_z0):
    rows = []
    for i, c in enumerate(couples, 1):
        try:
            row = run_couple(c, inject_z0)
        except Exception as e:
            log.warning("%s en echec: %s", c["id"], e)
            log.debug(traceback.format_exc())
            row = dict(id=c["id"], classe=c["classe"], erreur=f"{type(e).__name__}: {e}"[:300])
        rows.append(row)
        log.info("[%d/%d] %s %s frechet=%s passe=%s (%ss)", i, len(couples), c["id"],
                 row.get("strategy"), row.get("frechet_m"), row.get("passe"), row.get("calcul_s"))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true", help="ecrit baseline.json au lieu de latest.json")
    ap.add_argument("--out", help="chemin de sortie explicite")
    ap.add_argument("--ids", nargs="*", help="sous-ensemble de couples")
    ap.add_argument("--all", action="store_true", help="tous les couples, pas seulement le coeur")
    ap.add_argument("--inject-z0", action="store_true", help="altitudes forcees a 0 (test du juge)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    log.setLevel(logging.INFO)

    from alpineroute.config import VALHALLA_BASE_URL
    from alpineroute.dem.edition import signature
    from alpineroute.routing.network import valhalla_available
    if not valhalla_available():
        sys.exit(f"Valhalla injoignable sur {VALHALLA_BASE_URL} : banc impossible (tout passerait en raster)")

    couples = geo.load_couples()
    couples = [c for c in couples if (a.all or c["coeur"]) and (not a.ids or c["id"] in a.ids)]

    rows = _run_all(couples, a.inject_z0)

    out = dict(meta=dict(date=dt.datetime.now().isoformat(timespec="seconds"), code_hash=code_hash(),
                         valhalla=VALHALLA_BASE_URL, inject_z0=a.inject_z0, edition=signature(), n=len(rows),
                         seuils=metrics.THRESH),
               couples=rows)
    path = a.out or os.path.join(RESULTS, "baseline.json" if a.baseline else "latest.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(f"{len(rows)} couples -> {path}")


if __name__ == "__main__":
    main()
