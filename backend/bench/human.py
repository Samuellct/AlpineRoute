# taux entre humains : deux traces reelles qui relient les memes points passent-elles le seuil du banc ?
#   python -m bench.human     # -> results/human.json, chiffres seulement
# les points sont ceux du banc : meme decoupe des traces, du premier au dernier point commun aux deux.
# une trace entre dans plusieurs paires : l'intervalle tire les traces, jamais les paires

import datetime as dt
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from bench import geo
from bench.criteria import MARGIN, STRATA, stratum

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "human.json")
STEP_M = 20.0
CORRIDOR_M = 60.0
PASS_MIN = 0.8
MIN_STRAIGHT_M, MAX_DETOUR = 800.0, 2.2     # comme le coeur du banc
SAME_M, SAME_SHARE = 5.0, 0.9               # deux copies du meme enregistrement
COARSE_STEP_M, COARSE_SHARE = 100.0, 0.2
OFF_TRAIL_M = 30.0
DRAWS = 4000


def coarse_share(xy):
    """Part de la longueur en segments droits de plus de 100 m : trace dessinee, pas marchee."""
    s = np.hypot(*np.diff(xy, axis=0).T)
    return float(s[s > COARSE_STEP_M].sum() / max(s.sum(), 1e-9))


def trace_files(root=None):
    root = root or geo.REFSET_DIR
    found = glob.glob(os.path.join(root, "*", "*.gpx")) + glob.glob(os.path.join(root, "c2c-route", "*.json"))
    return sorted(os.path.relpath(f, root).replace(os.sep, "/").removesuffix(".json") for f in found
                  if os.path.basename(f) != "index.json")


def load_legs(root=None):
    """[(trace, xy a pas regulier)], traces dessinees ecartees."""
    from bench.refset_tools import legs
    out = []
    for name in trace_files(root):
        try:
            a = geo.lonlat({"source_file": name}, root)
        except Exception as e:
            print("illisible", name, e)
            continue
        if len(a) < 3 or coarse_share(geo.to93(*a.T)) > COARSE_SHARE:
            continue
        for i0, i1, _ in legs(a):
            out.append((name, geo.densify(geo.to93(*a[i0:i1 + 1].T), STEP_M)))
    return out


def common_part(a, b, tree_b=None):
    """Portions de a et b entre leurs premier et dernier points communs, None si ce n'est pas un trajet du banc."""
    d, j = (tree_b or cKDTree(b)).query(a)
    near = np.flatnonzero(d <= CORRIDOR_M)
    if len(near) < 2:
        return None
    i0, i1 = near[0], near[-1]
    lo, hi = sorted((j[i0], j[i1]))
    straight = np.hypot(*(a[i1] - a[i0]))
    if straight < MIN_STRAIGHT_M or max(i1 - i0, hi - lo) * STEP_M > MAX_DETOUR * straight:
        return None
    return a[i0:i1 + 1], b[lo:hi + 1]


def agreement(x, y, dist=CORRIDOR_M):
    """Plus faible des deux parts a moins de dist : precision et rappel du banc."""
    return min((cKDTree(y).query(x)[0] <= dist).mean(), (cKDTree(x).query(y)[0] <= dist).mean())


def interval(pairs, draws=DRAWS, seed=1):
    """pairs : {(trace, trace): taux}. -> taux moyen et intervalle a 95 %, tirage des traces"""
    if not pairs:
        return dict(pairs=0, traces=0, rate=None, ci95=None)
    names = sorted({t for k in pairs for t in k})
    at = np.array([[names.index(t) for t in k] for k in pairs])
    v = np.array(list(pairs.values()))
    rng, got = np.random.default_rng(seed), []
    for _ in range(draws):
        m = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        w = m[at[:, 0]] * m[at[:, 1]]
        if w.sum():
            got.append((v * w).sum() / w.sum())
    return dict(pairs=len(v), traces=len(names), rate=round(float(v.mean()), 3),
                ci95=[round(float(q), 3) for q in np.percentile(got, [2.5, 97.5])])


def off_trail_share(xy):
    """Part a plus de 30 m d'un sentier OSM ; None hors du relief de l'edition, ou les sentiers ne sont pas complets."""
    from alpineroute.dem.edition import sample_line
    from alpineroute.routing import summary
    ground, trails = sample_line(xy), summary.nearby_trails(xy)
    if trails is None or ground is None or (np.isfinite(ground["dem"]) & ~ground["coarse"]).mean() < 0.9:
        return None
    return float((summary.trail_speed(xy, trails, OFF_TRAIL_M) == 0).mean())


def measure(legs, share=off_trail_share):
    """-> {type de terrain: {(trace, trace): taux}}, le type vient de la trace qui sert de reference"""
    trees = [cKDTree(xy) for _, xy in legs]
    box = np.array([[*xy.min(axis=0), *xy.max(axis=0)] for _, xy in legs])
    got = defaultdict(lambda: defaultdict(list))
    for i, (na, a) in enumerate(legs):
        for k, (nb, b) in enumerate(legs):
            if na == nb or (box[i, :2] > box[k, 2:] + CORRIDOR_M).any() or (box[k, :2] > box[i, 2:] + CORRIDOR_M).any():
                continue
            part = common_part(a, b, trees[k])
            if part is None or agreement(*part, SAME_M) > SAME_SHARE:
                continue
            off = share(part[0])
            if off is not None:
                got[stratum(off)][tuple(sorted((na, nb)))].append(agreement(*part) >= PASS_MIN)
    return {s: {k: float(np.mean(v)) for k, v in got[s].items()} for s in STRATA}


def main():
    from alpineroute.dem.edition import signature
    legs = load_legs()
    rates = {s: interval(p) for s, p in measure(legs).items()}
    for r in rates.values():
        # seuil d'ouverture, fixe avant de lire l'app
        r["threshold"] = None if r["ci95"] is None else round(max(r["ci95"][0] - MARGIN, 0.0), 3)
    out = dict(meta=dict(date=dt.date.today().isoformat(), edition=signature(), traces=len({n for n, _ in legs}),
                         margin=MARGIN, draws=DRAWS), strata=rates)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
