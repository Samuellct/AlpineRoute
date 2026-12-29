# banc de reference : calcule chaque couple du coeur avec l'app, compare a la trace humaine
# a lancer sur le PC (valhalla du banc + MNT IGN en cache), pas en CI :
#   cd backend
#   conda run -n alpineroute python -m bench.run_refset            # -> bench/results/latest.json
#   conda run -n alpineroute python -m bench.run_refset --baseline # fige la reference, apres accord
# trois processus, chacun sur sa copie de la base : les segments enregistres comptent dans le resultat
# aucune geometrie n'est ecrite, seulement des chiffres (les traces sont sous licence restrictive)

import argparse
import atexit
import datetime as dt
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from bench import geo, metrics, witnesses
from bench.codehash import BACKEND, BENCH_VALHALLA, code_hash, data_ids
from bench.criteria import stratum

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

# profil par classe : rando = T4 (l'app propose T2 depuis la 2.9), alpi = glacier autorise
PROFILES = {"rando": dict(max_grade=4, glacier=False, climbing=False),
            "alpinisme": dict(max_grade=6, glacier=True, climbing=False, activity="alpinism"),
            "autre": dict(max_grade=4, glacier=False, climbing=False)}
MARGIN_M = 150.0
FORMAT = 2              # 2 : troncons types, type de terrain, donnees notees
DB = os.path.join(os.path.dirname(BACKEND), "data", "alpineroute.db")

log = logging.getLogger("bench")


def _bbox(*arrays):
    xy = np.vstack(arrays)
    x0, y0 = np.floor(xy.min(axis=0) - MARGIN_M)
    x1, y1 = np.ceil(xy.max(axis=0) + MARGIN_M)
    b93 = {"xmin": float(x0), "ymin": float(y0), "xmax": float(x1), "ymax": float(y1)}
    (lon0, lat0), (lon1, lat1) = geo.to84(np.array([[x0, y0], [x1, y1]]))
    return b93, {"lon_min": lon0, "lat_min": lat0, "lon_max": lon1, "lat_max": lat1}


def _relief(b93, bw):
    """MNT a 1 m sous le couple : l'edition d'abord, l'IGN seulement si elle ne couvre pas tout."""
    from alpineroute.config import NODATA_VALUE
    from alpineroute.dem.download import get_dem
    from alpineroute.dem.edition import read_terrain
    got = read_terrain({k: int(v) for k, v in b93.items()}, 1)
    if got is None:
        d = get_dem(b93, resolution=1.0, bbox_wgs84=bw)
        return geo.Mnt(d.dem, d.transform, NODATA_VALUE)
    return geo.Mnt(got["dem"], got["transform"], NODATA_VALUE)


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


LEAK_SHARE = 0.3        # une trace de la bibliotheque qui couvre plus du couple lui donne la reponse


def leaking(ref, traces):
    """Noms des traces {nom: xy} qui couvrent plus de 30 % de la reference, a 60 m."""
    ref = geo.densify(ref, 20.0)
    return sorted(n for n, xy in traces.items()
                  if (cKDTree(geo.densify(xy, 20.0)).query(ref)[0] <= metrics.THRESH["corridor_m"]).mean() > LEAK_SHARE)


def _library():
    """{fichier: trace L93} de la bibliotheque de l'app"""
    from alpineroute.alpine.index import load_index
    from alpineroute.config import GPX_DIR
    return {e["gpx_file"]: geo.to93(*geo.read_gpx(os.path.join(GPX_DIR, e["gpx_file"]))[:, :2].T) for e in load_index()}


def set_library(without=()):
    """Charge la bibliotheque et ses segments en base, sauf les fichiers donnes ; None = rien. -> nombre de traces"""
    from alpineroute.alpine.index import load_index, sync_to_sqlite
    from alpineroute.routing.gpx_graph import rebuild_gpx_graph
    entries = [] if without is None else [e for e in load_index() if e["gpx_file"] not in without]
    sync_to_sqlite(entries, os.environ["ALPINEROUTE_BENCH_DB"])      # la copie du banc, jamais la vraie base
    rebuild_gpx_graph(entries)
    return len(entries)


OFF_TRAIL_M = 30.0      # le GPS d'une trace reelle s'ecarte de 15 m d'un sentier sans l'avoir quitte


def _trails(*lines):
    from alpineroute.routing.summary import nearby_trails
    return nearby_trails(np.vstack(lines))


def _trail_dist(trails):
    """f(xy) -> m jusqu'au sentier le plus proche"""
    import shapely
    if trails is None or not len(trails):
        return None
    tree = shapely.STRtree(trails.geometry.values)
    return lambda xy: tree.query_nearest(shapely.points(xy), return_distance=True, all_matches=False)[1]


def _off_trail_share(route, ref, trails):
    """Part hors sentier OSM du trace calcule et de la trace reelle."""
    from alpineroute.routing import summary
    a, b = geo.densify(route, 5.0), geo.densify(ref, 5.0)
    if trails is None:
        return None
    return dict(zip(("calcul", "reel"), (round(float((summary.trail_speed(v, trails, OFF_TRAIL_M) == 0).mean()), 3)
                                         for v in (a, b))))


def _with_z(xy, mnt):
    return [[lo, la, None if np.isnan(z) else z] for (lo, la), z in zip(geo.to84(xy).tolist(), mnt.z(xy).tolist())]


def compute(c):
    """L'app sur un couple. -> (ligne du resultat, itineraire GeoJSON)"""
    from alpineroute.api.models import RouteRequest, HikerProfile
    from alpineroute.pipeline import run_pipeline

    prof = c.get("profil") or PROFILES[c["classe"]]
    row = dict(id=c["id"], classe=c["classe"], profil=prof)
    row["exclues"] = leaking(geo.reference_xy(c), _library())
    row["bibliotheque"] = set_library(row["exclues"])
    (slon, slat), (elon, elat) = c["start_lonlat"], c["end_lonlat"]
    req = RouteRequest(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon,
                       profile=HikerProfile(**prof), save=False)
    t0 = time.time()
    res = run_pipeline(req, keep_origins=True)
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
    return row, feat


def score(c, row, feat, inject_z0=False):
    """Compare l'itineraire a la trace humaine et le passe aux controles."""
    import shapely
    from alpineroute.dem.edition import covers
    from alpineroute.routing.check import around
    from alpineroute.routing.hybrid import thin_origins
    from alpineroute.routing.summary import moving_hours

    prof = row["profil"]
    coords = np.array([[p[0], p[1], np.nan if len(p) < 3 or p[2] is None else p[2]]
                       for p in feat["geometry"]["coordinates"]], float)
    xy = geo.to93(coords[:, 0], coords[:, 1])
    keep = geo.dedup(xy)
    xy, z = xy[keep], coords[keep, 2]
    origins = thin_origins(feat["properties"]["origins"], keep.tolist())
    if inject_z0:
        z = np.zeros_like(z)  # regression volontaire, doit faire tomber I3

    ref = geo.reference_xy(c)
    b93, bw = _bbox(xy, ref)
    mnt = _relief(b93, bw)
    glacier = _glacier_fn(b93, mnt)
    trails = _trails(xy, ref)
    near = around([c["start_lonlat"][::-1], c["end_lonlat"][::-1]])
    props = feat["properties"]
    hours = moving_hours([feat["geometry"]["coordinates"], _with_z(ref, mnt)])
    slope = dict(zip(("slope_max", "slope_run_m"), metrics.profile_slope(prof)))
    ev = metrics.evaluate(xy, z, props, c, ref, mnt, glacier, clear=lambda p: shapely.contains_xy(near, p[:, 0], p[:, 1]),
                          profile={**prof, **slope}, origins=origins,
                          trail_dist=_trail_dist(trails) if covers("osm", b93) else None, main=not row["hors_profil"],
                          hours=hours)
    row["hors_sentier"] = _off_trail_share(xy, ref, trails)
    row["terrain"] = row["hors_sentier"] and stratum(row["hors_sentier"]["reel"])
    row["duree"] = props.get("duration")
    row["duree_ref_h"] = round(hours[1], 2)
    row["glacier_pct"] = props.get("glacier_pct")
    row.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in ev.items()})
    return row


# ---- lots paralleles ----

def _own_db(src=DB):
    """Copie de la base pour ce processus, avant tout import de alpineroute. -> chemin"""
    if "ALPINEROUTE_BENCH_DB" not in os.environ:
        tmp = tempfile.mkdtemp(prefix="bench_")
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)
        path = os.path.join(tmp, "alpineroute.db")
        shutil.copyfile(src, path)
        os.environ.update(ALPINEROUTE_BENCH_DB=path, ALPINEROUTE_DB_PATH=path)
    os.environ.setdefault("ALPINEROUTE_VALHALLA_URL", BENCH_VALHALLA)
    os.environ["ALPINEROUTE_LOCAL_GPX_DIR"] = ""        # la bibliotheque privee donnerait la reponse
    return os.environ["ALPINEROUTE_BENCH_DB"]


def _worker_init():
    os.environ.pop("ALPINEROUTE_BENCH_DB", None)
    _own_db()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")


def _safe(job):
    c, inject_z0 = job
    try:
        return score(c, *compute(c), inject_z0)
    except Exception as e:
        log.debug(traceback.format_exc())
        return dict(id=c["id"], classe=c["classe"], erreur=f"{type(e).__name__}: {e}"[:300])


def _witness(w):
    return witnesses.run(w, set_library)


def _run_all(couples, inject_z0, jobs, others=()):
    """-> (lignes des couples, lignes des temoins)"""
    # les plus longs d'abord, sinon un gros couple finit seul
    todo = sorted(couples, key=lambda c: -c["ref_len_m"])
    rows = []
    with ProcessPoolExecutor(jobs, initializer=_worker_init) as ex:
        told = ex.map(_witness, others)
        for i, row in enumerate(ex.map(_safe, [(c, inject_z0) for c in todo]), 1):
            rows.append(row)
            print(f"[{i}/{len(todo)}] {row['id']} {row.get('erreur') or row.get('strategy')} "
                  f"passe={row.get('passe')} ({row.get('calcul_s')} s)", flush=True)
        told = list(told)
    return sorted(rows, key=lambda r: r["id"]), told


def _control_couples():
    """Jeu de controle, une seule lecture par version."""
    with open(os.path.join(HERE, "refset", "control.json"), encoding="utf-8") as f:
        couples = json.load(f)["couples"]
    path = os.path.join(RESULTS, "control.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            if json.load(f)["meta"]["version"].split(".")[0] == _version().split(".")[0]:
                sys.exit("jeu de controle deja lu pour cette version : le relire en ferait un jeu de reglage")
    return couples, path


def _version():
    import tomllib
    with open(os.path.join(BACKEND, "pyproject.toml"), "rb") as f:
        return tomllib.load(f)["project"]["version"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", action="store_true", help="ecrit baseline.json au lieu de latest.json")
    ap.add_argument("--out", help="chemin de sortie explicite")
    ap.add_argument("--ids", nargs="*", help="sous-ensemble de couples")
    ap.add_argument("--all", action="store_true", help="tous les couples, pas seulement le coeur")
    ap.add_argument("--no-witnesses", action="store_true", help="sans les trajets temoins")
    ap.add_argument("--open-sealed-control", action="store_true",
                    help="calcule le jeu de controle : une seule fois par version, quand plus rien n'est a regler")
    ap.add_argument("--jobs", type=int, default=3, help="processus en parallele (environ 2 Go chacun)")
    ap.add_argument("--inject-z0", action="store_true", help="altitudes forcees a 0 (test du juge)")
    a = ap.parse_args(argv)
    if a.ids and not a.out:
        sys.exit("un sous-ensemble ne remplace pas la mesure : ajouter --out")

    db = _own_db()
    from alpineroute.config import VALHALLA_BASE_URL
    data = data_ids(VALHALLA_BASE_URL, db)
    if data["tiles"] is None:
        sys.exit(f"Valhalla injoignable sur {VALHALLA_BASE_URL} : banc impossible (tout passerait en raster)")
    if data["segments"] is None:
        sys.exit(f"aucun segment enregistre dans {DB} : lancer l'app une fois, elle les charge au demarrage")

    path = a.out or os.path.join(RESULTS, "baseline.json" if a.baseline else "latest.json")
    others = [] if a.no_witnesses or a.ids or a.open_sealed_control else witnesses.load()
    couples = geo.load_couples()
    if a.open_sealed_control:
        couples, path = _control_couples()
        a.all = True
    couples = [c for c in couples if (a.all or c["coeur"]) and (not a.ids or c["id"] in a.ids)]
    code = code_hash()
    rows, told = _run_all(couples, a.inject_z0, a.jobs, others)
    if code != code_hash():
        sys.exit("le code a change pendant la passe, resultat jete")

    out = dict(meta=dict(format=FORMAT, date=dt.datetime.now().isoformat(timespec="seconds"), version=_version(),
                         code_hash=code, data=data, inject_z0=a.inject_z0, n=len(rows), seuils=metrics.THRESH),
               couples=rows, witnesses=told)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(f"{len(rows)} couples -> {path}")


if __name__ == "__main__":
    main()
