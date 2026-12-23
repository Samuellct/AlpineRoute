# metriques route / trace de reference + invariants I1 a I7
# seuils provisoires : plancher humain mesure a l'audit (P75 hors reseau 59 m -> 60 m)

import numpy as np
from scipy.spatial import cKDTree

from bench import geo
from bench.criteria import class_summary, danger, worst_case  # noqa: F401  (critere par classe)

THRESH = dict(
    max_gap_m=30.0,        # I1 pas max entre deux points
    end_snap_m=100.0,      # I2 ecart aux points demandes
    zmnt_med_abs_m=5.0,    # I3 mediane |z - MNT|
    dplus_tol_frac=0.05,   # I4
    dplus_tol_abs_m=20.0,
    smax_deg=45.0,         # I5 pente max du profil (provisoire)
    smax_run_m=20.0,
    detour_max=3.0,        # I7
    corridor_m=60.0,       # passage : precision et rappel a 60 m >= 0.8
    pass_min=0.8,
)


def _rs(xy, step):
    return geo.densify(xy, step) if len(xy) > 1 else xy


def frechet_discrete(a, b, max_pts=500, min_step=10.0):
    """Frechet discret apres reechantillonnage (<= max_pts pts par ligne).
    shapely.frechet_distance met plusieurs minutes sur 2 x 2000 pts"""
    a = _rs(a, max(min_step, geo.length(a) / max_pts))
    b = _rs(b, max(min_step, geo.length(b) / max_pts))
    n, m = len(a), len(b)
    D = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    ca = np.empty((n, m))
    ca[0] = np.maximum.accumulate(D[0])
    ca[:, 0] = np.maximum.accumulate(D[:, 0])
    for i in range(1, n):
        prev, cur = ca[i - 1], ca[i]
        best = np.minimum(prev[1:], prev[:-1])
        for j in range(1, m):
            v = best[j - 1] if best[j - 1] < cur[j - 1] else cur[j - 1]
            cur[j] = v if v > D[i, j] else D[i, j]
    return float(ca[-1, -1])


def similarity(route, ref, corridor=THRESH["corridor_m"]):
    p, r = _rs(route, 2.0), _rs(ref, 2.0)
    dpr, _ = cKDTree(r).query(p)
    drp, _ = cKDTree(p).query(r)
    out = dict(
        frechet_m=frechet_discrete(route, ref),
        hausdorff_m=float(max(dpr.max(), drp.max())),
        mean_route_to_ref_m=float(dpr.mean()),
        precision_15m=float((dpr <= 15).mean()), recall_15m=float((drp <= 15).mean()),
        precision_60m=float((dpr <= corridor).mean()), recall_60m=float((drp <= corridor).mean()),
        len_route_m=geo.length(route), len_ref_m=geo.length(ref),
    )
    out["len_ratio"] = out["len_route_m"] / max(out["len_ref_m"], 1.0)
    out["passe"] = bool(out["precision_60m"] >= THRESH["pass_min"] and out["recall_60m"] >= THRESH["pass_min"])
    return out


# ---- terrain ----

def slope_deg(xy, mnt, h=3.0):
    """pente du terrain a l'echelle ~6 m (differences centrees a +-h), pas au pixel"""
    n = len(xy)
    pts = np.vstack([xy + [h, 0], xy - [h, 0], xy + [0, h], xy - [0, h]])
    z = mnt.z(pts)
    gx = (z[:n] - z[n:2 * n]) / (2 * h)
    gy = (z[2 * n:3 * n] - z[3 * n:]) / (2 * h)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def runs_over(flag, d):
    """longueurs (m) des suites de True le long de d (abscisse cumulee)"""
    out, i, n = [], 0, len(flag)
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            out.append(float(d[min(j + 1, n - 1)] - d[i]))
            i = j + 1
        else:
            i += 1
    return out


# ---- invariants ----

def _inv(iid, ok, valeur, seuil):
    return dict(id=iid, ok=None if ok is None else bool(ok), valeur=valeur, seuil=seuil)


def invariants(route, z, props, mnt, couple, glacier=None, no_glacier=False, smax=None):
    """route : (n,2) L93 ; z : (n,) ou None ; glacier : f(xy) -> bool array.
    ok = None quand l'invariant n'est pas evaluable"""
    T = THRESH
    smax = smax or T["smax_deg"]
    res = []
    d = geo.cum(route)
    dens = _rs(route, 5.0)
    dd = geo.cum(dens)
    start = geo.to93(*couple["start_lonlat"])[0]
    end = geo.to93(*couple["end_lonlat"])[0]

    step = np.hypot(*np.diff(route, axis=0).T)
    gap = float(step.max()) if len(step) else 0.0
    res.append(_inv("I1", gap <= T["max_gap_m"], round(gap, 1), T["max_gap_m"]))

    s = float(np.hypot(*(route[0] - start)))
    e = float(np.hypot(*(route[-1] - end)))
    res.append(_inv("I2", max(s, e) <= T["end_snap_m"], [round(s), round(e)], T["end_snap_m"]))

    # I3 : altitude presente partout, jamais <= 0, coherente avec le MNT
    zm = mnt.z(route)
    zz = np.full(len(route), np.nan) if z is None else np.asarray(z, float)
    absent = float(np.mean(~np.isfinite(zz)))
    nul = float(np.mean(np.isfinite(zz) & (zz <= 0)))
    both = np.isfinite(zz) & np.isfinite(zm)
    mad = float(np.median(np.abs(zz[both] - zm[both]))) if both.any() else None
    ok3 = absent == 0 and nul == 0 and (mad is None or mad <= T["zmnt_med_abs_m"])
    res.append(_inv("I3", ok3, dict(absente=round(absent, 3), nulle=round(nul, 3),
                                    ecart_mnt_m=None if mad is None else round(mad, 1)),
                    T["zmnt_med_abs_m"]))

    dp_mnt = geo.dplus_hyst(mnt.z(dens), 5.0)
    dp_out = props.get("dplus_m")
    if dp_out is not None and dp_mnt == dp_mnt:
        tol = max(T["dplus_tol_frac"] * dp_mnt, T["dplus_tol_abs_m"])
        res.append(_inv("I4", abs(dp_out - dp_mnt) <= tol,
                        dict(annonce=round(float(dp_out)), mnt=round(dp_mnt)), round(tol)))
    else:
        res.append(_inv("I4", None, None, None))

    sl = slope_deg(dens, mnt)
    rr = runs_over(sl > smax, dd)
    longest = max(rr) if rr else 0.0
    res.append(_inv("I5", longest <= T["smax_run_m"],
                    dict(suite_max_m=round(longest), total_m=round(sum(rr)),
                         pente_max=round(float(np.nanmax(sl))) if np.isfinite(sl).any() else None),
                    dict(pente=smax, suite_m=T["smax_run_m"])))

    if glacier is not None:
        pct = 100.0 * float(np.mean(glacier(dens)))
        res.append(_inv("I6", (pct == 0.0) if no_glacier else None, round(pct, 1), 0 if no_glacier else "info"))
    else:
        res.append(_inv("I6", None, None, None))

    st = float(np.hypot(*(start - end)))
    ratio = geo.length(route) / max(st, 1.0)
    res.append(_inv("I7", ratio <= T["detour_max"] and geo.length(route) >= st - 1,
                    round(ratio, 2), T["detour_max"]))
    return res


def evaluate(route, z, props, couple, ref, mnt, glacier=None, no_glacier=False, smax=None):
    out = similarity(route, ref)
    out["invariants"] = invariants(route, z, props, mnt, couple, glacier, no_glacier, smax)
    out.update(danger(route, mnt, smax or THRESH["smax_deg"]))
    out.update(worst_case(route, ref, mnt))
    dr, rr = _rs(route, 5.0), _rs(ref, 5.0)
    zr, zf = mnt.z(dr), mnt.z(rr)
    out["dplus_route_m"] = geo.dplus_hyst(zr)
    out["dplus_ref_m"] = geo.dplus_hyst(zf)
    t_route, t_ref = geo.tobler_time(dr, zr), geo.tobler_time(rr, zf)
    # opt_gap : temps modele du chemin / temps modele de la trace (1 = equivalent)
    out["opt_gap"] = t_route / t_ref if t_ref else None
    return out
