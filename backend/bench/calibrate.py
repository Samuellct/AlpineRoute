# calage des vitesses du modele sur les traces horodatees (hors depot), troncons de 50 m
#   python -m bench.calibrate            # -> results/calibration.json, chiffres seulement
# regles : la trace est l'unite d'independance (tirages et validation par trace, jamais par troncon),
# erreur robuste sur le log du rapport reel / modele, et un reglage dont l'intervalle contient
# deja la valeur en place ne bouge pas

import argparse
import datetime as dt
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import gpxpy
import numpy as np
import rasterio
import shapely

from bench import geo

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "calibration.json")
PAUSE_S = 180                   # trou d'enregistrement ou arret : troncon ecarte
SPEED_MS = (0.15, 2.5)
DRAWS = 400
MIN_TRACES = 5                  # en dessous, pas d'intervalle qui vaille
COLS = ("length", "seconds", "grad", "slope", "rough", "on", "glacier", "lc", "trail")
# valeurs en place malgre la mesure, ou sans mesure
WHY = {
    "LANDCOVER_MULTIPLIERS.mineral": "garde a 1 : la rugosite compte deja le caillou, 1,1 eloigne les traces d'alpinisme",
    "LANDCOVER_MULTIPLIERS.forest": "borne a 1 : plus vite que dans l'herbe, sans doute des sentiers absents d'OSM",
    "LANDCOVER_MULTIPLIERS.open_forest": "aligne sur la foret, une seule trace",
}
TRAIL_CLASSES = ("other", "trail_t1t2", "trail_default", "trail_t3", "trail_t4", "trail_t5", "trail_t6")


def load_traces():
    with open(os.path.join(geo.REFSET_DIR, "traces_horodatees.json"), encoding="utf-8") as f:
        return json.load(f)


def read_timed(name):
    with open(os.path.join(geo.REFSET_DIR, name), encoding="utf-8") as f:
        g = gpxpy.parse(f)
    a = np.array([(p.longitude, p.latitude, p.time.timestamp() if p.time else np.nan)
                  for t in g.tracks for s in t.segments for p in s.points], float)
    return clean_clock(geo.to93(a[:, 0], a[:, 1]), a[:, 2])


def clean_clock(xy, t):
    """Garde tous les points de la ligne ; une heure absente, repetee ou qui recule est interpolee."""
    seen = np.fmax.accumulate(np.where(np.isfinite(t), t, -np.inf))
    good = np.isfinite(t) & (t > np.r_[-np.inf, seen[:-1]])
    a, b = np.flatnonzero(good)[[0, -1]]
    xy, t, good = xy[a:b + 1], t[a:b + 1], good[a:b + 1]
    d = geo.cum(xy)
    return xy, np.interp(d, d[good], t[good])


def segments(name):
    """Troncons de 50 m d'une trace, sur le relief de l'edition."""
    from alpineroute.cost.glacier import load_glaciers
    from alpineroute.cost.landcover import read_edition_classes
    from alpineroute.cost.trails import get_trail_gdf
    from alpineroute.dem.edition import sample_line
    from alpineroute.routing.summary import CHORD_M, STEP_M, TRAIL_SNAP_M
    xy, t = read_timed(name)
    d = geo.cum(xy)
    s = np.arange(0, d[-1], STEP_M)
    p = np.c_[np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])]
    ground = sample_line(p)
    if ground is None:
        return np.empty((0, len(COLS)))
    clock = np.interp(s, d, t)
    # plus long trou d'horloge touche par chaque point
    gap = np.r_[np.diff(t), 0][np.clip(np.searchsorted(d, s, side="right") - 1, 0, len(t) - 1)]
    b = {"xmin": p[:, 0].min() - 50, "ymin": p[:, 1].min() - 50, "xmax": p[:, 0].max() + 50, "ymax": p[:, 1].max() + 50}
    pts = shapely.points(p)
    trails = get_trail_gdf(b)
    tree = shapely.STRtree(trails.geometry.values)
    i, j = tree.query_nearest(pts, max_distance=TRAIL_SNAP_M, all_matches=False)
    cls = np.full(len(p), -1)
    names = trails["trail_class"].to_numpy()
    cls[i] = [TRAIL_CLASSES.index(names[k]) if names[k] in TRAIL_CLASSES else 0 for k in j]
    ice = shapely.STRtree(load_glaciers(b).geometry.values)
    on_ice = np.zeros(len(p), bool)
    on_ice[np.unique(ice.query(pts, predicate="intersects")[0])] = True
    lc = np.zeros(len(p), int)
    found = read_edition_classes({k: float(v) for k, v in b.items()})
    if found is not None:
        grid, tr = found
        r, c = rasterio.transform.rowcol(tr, p[:, 0], p[:, 1])
        lc = grid[np.clip(r, 0, grid.shape[0] - 1), np.clip(c, 0, grid.shape[1] - 1)]
    n = int(CHORD_M / STEP_M)
    rows = []
    for a in range(0, len(s) - n, n):
        w = slice(a, a + n + 1)
        length, sec = n * STEP_M, clock[a + n] - clock[a]
        dz = ground["dem"][a + n] - ground["dem"][a]
        if gap[w].max() > PAUSE_S or not SPEED_MS[0] <= length / sec <= SPEED_MS[1] or not np.isfinite(dz):
            continue
        rows.append((length, sec, dz / length, np.nanmean(ground["slope"][w]), np.nanmean(ground["roughness"][w]),
                     (cls[w] >= 0).mean(), on_ice[w].mean(), np.bincount(lc[w]).argmax(),
                     np.bincount(cls[w] + 1).argmax() - 1))
    out = np.array(rows, float).reshape(-1, len(COLS))
    return out[np.isfinite(out).all(axis=1)]


def model_pace(d, up=None, down=None, rough=None, trail=None):
    """Allure du modele (s/m) sur chaque troncon, sans vitesse par classe de sentier sauf si trail
    (dict classe -> vitesse) ; up, down, rough : reglages a l'essai."""
    from alpineroute import config as C
    rough = C.ROUGHNESS_PER_M if rough is None else rough
    vertical = np.where(d["grad"] > 0, up or C.VERTICAL_SPEED_UP_MH, down or C.VERTICAL_SPEED_DOWN_MH)
    th, on = np.degrees(np.arctan(d["grad"])), d["on"] >= 0.5
    a = np.exp(C.WALK_SLOPE * th + C.WALK_SLOPE_SQ * th ** 2)
    a = np.where(np.abs(th) > C.STEEP_WALK_DEG, np.minimum(a, np.abs(d["grad"]) * C.FLAT_SPEED_KMH * 1000 / vertical), a)
    versant = np.exp(np.where(on, C.HILLSLOPE_ON_TRAIL, C.HILLSLOPE_OFF_TRAIL) * d["slope"])
    speed = np.ones(len(on))
    for name, v in (trail or {}).items():
        if name in TRAIL_CLASSES:
            speed[on & (d["trail"] == TRAIL_CLASSES.index(name))] = v
    return 3.6 / C.FLAT_SPEED_KMH * a * versant * np.where(on, 1 / speed, 1 + rough * d["rough"])


def by_trace(fn, tid, keep, draws=DRAWS, seed=0):
    """fn(indices) sur tout, puis sur des tirages de traces. -> dict valeur, intervalle a 95 %, effectifs"""
    ids = np.unique(tid[keep])
    where = {i: np.flatnonzero(keep & (tid == i)) for i in ids}
    out = {"n_traces": len(ids), "n_segments": int(keep.sum())}
    if len(ids) < MIN_TRACES:
        return {**out, "value": None, "ci95": None}
    rng = np.random.default_rng(seed)
    got = [fn(np.concatenate([where[i] for i in rng.choice(ids, len(ids))])) for _ in range(draws)]
    return {**out, "value": round(float(fn(np.flatnonzero(keep))), 3),
            "ci95": [round(float(v), 3) for v in np.percentile(got, [2.5, 97.5])]}


def _median_by_trace(v, tid):
    """Mediane ponderee : chaque trace pese autant, quel que soit son nombre de troncons."""
    ids, inv, n = np.unique(tid, return_inverse=True, return_counts=True)
    o = np.argsort(v)
    w = np.cumsum(1 / n[inv][o])
    return v[o][np.searchsorted(w, w[-1] / 2)]


def fit(d, tid):
    from alpineroute import config as C
    from alpineroute.cost.landcover import CLASS_NAMES
    on, off = d["on"] >= 0.95, d["on"] <= 0.05
    ice, rock = d["glacier"] > 0.9, d["glacier"] < 0.1
    th = np.degrees(np.arctan(d["grad"]))
    pace = d["seconds"] / d["length"]
    ratio = pace / model_pace(d)
    med = lambda v: (lambda i: _median_by_trace(v[i], tid[i]))  # noqa: E731
    out = {}

    def put(name, current, unit, r):
        out[name] = {"in_use": current, "unit": unit, **r}
        if current is not None and r["ci95"] is not None:
            out[name]["in_ci95"] = r["ci95"][0] <= current <= r["ci95"][1]
        if name in WHY:
            out[name]["note"] = WHY[name]

    vert = np.abs(d["grad"]) / pace * 3600      # m/h
    steep = np.abs(th) > C.STEEP_WALK_DEG
    for n, k in (("UP", th > 0), ("DOWN", th < 0)):
        name = f"VERTICAL_SPEED_{n}_MH"
        put(name, getattr(C, name), "m/h", by_trace(med(vert), tid, k & steep & rock))

    ks = np.arange(0, 12.1, 0.5)
    smooth = np.log(pace / model_pace(d, rough=0.0))

    def best_rough(i):
        e = [np.median(np.abs(smooth[i] - np.log1p(k * d["rough"][i]))) for k in ks]
        return ks[int(np.argmin(e))]
    put("ROUGHNESS_PER_M", C.ROUGHNESS_PER_M, "1/m", by_trace(best_rough, tid, off & rock, draws=150))

    # niveau general : petits arrets sous 3 min compris, la fourchette de duree le reprend.
    # le trace ne depend que des rapports : sol et classes sont rapportes au niveau sur sentier T1 / T2
    put("level.on_trail", None, "reel / modele", by_trace(med(ratio), tid, on & rock))
    put("level.off_trail", None, "reel / modele", by_trace(med(ratio), tid, off & rock))
    put("level.glacier", None, "reel / modele", by_trace(med(ratio), tid, off & ice))
    base = _median_by_trace(ratio[on & rock & (d["trail"] == 1)], tid[on & rock & (d["trail"] == 1)])
    for code, name in CLASS_NAMES.items():
        if name in ("grass", "mineral", "shrub", "open_forest", "forest"):
            put(f"LANDCOVER_MULTIPLIERS.{name}", C.LANDCOVER_MULTIPLIERS[name], "facteur",
                by_trace(med(ratio / base), tid, off & rock & (d["lc"] == code)))
    # T4 a T6 : trop peu de traces une par une, un seul chiffre
    for name, k in (("trail_default", d["trail"] == 2), ("trail_t3", d["trail"] == 3), ("trail_t4", d["trail"] >= 4)):
        put(f"TRAIL_SPEED.{name}", C.TRAIL_SPEED[name], "vitesse relative",
            by_trace(med(base / ratio), tid, on & rock & k))
    return out


def _trace_ratios(d, tid, pace):
    m = pace * d["length"]
    return np.array([d["seconds"][tid == i].sum() / m[tid == i].sum() for i in np.unique(tid)])


def _spread(r):
    """Erreur de duree par trace, une fois le niveau general retire."""
    return {"level": round(float(np.median(r)), 3), "median_abs_error": round(float(np.median(np.abs(r / np.median(r) - 1))), 3)}


def cross_validation(d, tid):
    """Chaque trace est prevue par des reglages cales sur toutes les autres."""
    from alpineroute import config as C
    th, on = np.degrees(np.arctan(d["grad"])), d["on"] >= 0.95
    rock, pace = d["glacier"] < 0.1, d["seconds"] / d["length"]
    vert, got = np.abs(d["grad"]) / pace * 3600, []
    for i in np.unique(tid):
        rest = tid != i

        def m(v, k):
            return _median_by_trace(v[rest & rock & k], tid[rest & rock & k])
        up, down = m(vert, th > C.STEEP_WALK_DEG), m(vert, th < -C.STEEP_WALK_DEG)
        r = pace / model_pace(d, up, down)
        base = m(r, on & (d["trail"] == 1))
        t4 = base / m(r, on & (d["trail"] >= 4))
        trail = {"trail_t3": base / m(r, on & (d["trail"] == 3)), "trail_t4": t4, "trail_t5": t4, "trail_t6": t4}
        here = {k: v[tid == i] for k, v in d.items()}
        got.append(_trace_ratios(here, tid[tid == i], model_pace(here, up, down, trail=trail))[0])
    old = {"trail_t3": 0.97, "trail_t4": 0.95, "trail_t5": 0.92, "trail_t6": 0.9}
    return {"n": len(got), "before": _spread(_trace_ratios(d, tid, model_pace(d, 600, 600, trail=old))),
            "adopted": _spread(_trace_ratios(d, tid, model_pace(d, trail=C.TRAIL_SPEED))),
            "left_out": _spread(np.array(got))}


def collect(workers=3):
    names = sorted(load_traces())
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(segments, names))
    tid = np.concatenate([np.full(len(p), i) for i, p in enumerate(parts)])
    a = np.concatenate(parts)
    return names, {c: a[:, i] for i, c in enumerate(COLS)}, tid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    from alpineroute.dem.edition import signature
    names, d, tid = collect()
    res = {"meta": {"date": dt.date.today().isoformat(), "edition": signature(), "traces": int(len(np.unique(tid))),
                    "segments": len(tid), "draws": DRAWS}, "parameters": fit(d, tid), "traces": cross_validation(d, tid)}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(res["meta"], res["traces"])
    for k, v in res["parameters"].items():
        print(f"{k:34} {v['in_use']} -> {v['value']} {v['ci95']} n={v['n_traces']}/{v['n_segments']}"
              f"{'' if v.get('in_ci95', True) else '  hors intervalle'}")


if __name__ == "__main__":
    main()
