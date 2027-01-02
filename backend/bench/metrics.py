# metriques route / trace de reference + controles de validite I1 a I12
# seuils provisoires : plancher humain mesure a l'audit (P75 hors reseau 59 m -> 60 m)

import numpy as np
from scipy.spatial import cKDTree

from bench import geo
from bench.criteria import danger, worst_case

THRESH = dict(
    max_gap_m=30.0,        # I1 pas max entre deux points, sauf le long d'un sentier OSM droit
    gap_trail_m=10.0,
    end_snap_m=100.0,      # I2 ecart aux points demandes
    zmnt_med_abs_m=5.0,    # I3 mediane |z - MNT|
    dplus_tol_frac=0.05,   # I4
    dplus_tol_abs_m=20.0,
    smax_deg=45.0,         # I5 pente max quand le profil n'en donne pas
    smax_run_m=20.0,
    detour_max=3.0,        # I7
    glacier_tol_pct=2.0,   # I8 part annoncee contre part mesuree
    dist_tol_frac=0.01,    # I9 distance annoncee contre geometrie
    dist_tol_abs_m=20.0,
    corridor_m=60.0,       # passage : precision et rappel a 60 m >= 0.8
    pass_min=0.8,
)
REF_TRAIL_M = 15.0         # le GPS d'une trace reelle ne colle pas au sentier
CLIMB_RUN_M = 40.0         # alpinisme : metres d'affilee toleres dans un ressaut, fixe pour comparer les versions
GLACIER_TOUCH_M = 20.0     # precision des contours, comme l'app
HARD_TRAIL_M = 50.0        # I11 : sentier trop difficile, moins long se signale seulement
ORIGINS = {"osm", "gpx", "offtrail", "via_ferrata"} | {f"osm_t{g}" for g in range(1, 7)}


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


def off_trail(route, origins, profile):
    """-> f(points, abscisses) : le point est-il hors des sentiers du profil ?
    l'origine du troncon decide, jamais la distance a un sentier"""
    d = geo.cum(route)
    off = np.array([_outside(o, profile) for o in origins])

    def f(xy, s):
        return off[np.clip(np.searchsorted(d, s - 1e-6), 0, len(off) - 1)]
    return f


def _grade(origin):
    return int(origin[5:]) if origin.startswith("osm_t") else 0


def _outside(origin, profile):
    if origin == "via_ferrata":
        return not profile.get("climbing")
    return origin == "offtrail" or _grade(origin) > profile.get("max_grade", 4)


def profile_slope(prof):
    """Regle de pente de l'app pour ce profil. -> (pente, longueur toleree au-dela)"""
    from alpineroute.api.models import HikerProfile
    from alpineroute.cost.steep import slope_limits
    free, limit = slope_limits(HikerProfile(**prof))
    return (free, CLIMB_RUN_M) if limit > free else (limit, THRESH["smax_run_m"])


def _slope_rule(profile):
    """(pente, longueur toleree au-dela) du profil"""
    return profile.get("slope_max", THRESH["smax_deg"]), profile.get("slope_run_m", THRESH["smax_run_m"])


def beyond_m(route, origins, profile):
    """Metres suivis au-dela du profil : {cotation, via_ferrata}"""
    step = np.r_[0, np.hypot(*np.diff(route, axis=0).T)]
    hard = np.array([_grade(o) > profile.get("max_grade", 4) for o in origins])
    iron = np.array([o == "via_ferrata" for o in origins]) & (not profile.get("climbing"))
    return dict(cotation=round(float(step[hard].sum())), via_ferrata=round(float(step[iron].sum())))


def _gap(route, trail_dist):
    """Plus long pas entre deux points, hors segments droits qui suivent un sentier."""
    step = np.hypot(*np.diff(route, axis=0).T)
    long = np.flatnonzero(step > THRESH["max_gap_m"])
    if trail_dist is not None and len(long):
        a, b = route[long], route[long + 1]
        off = np.max([trail_dist(a + (b - a) * f) for f in (0.25, 0.5, 0.75)], axis=0)
        step[long[off <= THRESH["gap_trail_m"]]] = 0
    return float(step.max()) if len(step) else 0.0


def invariants(route, z, props, mnt, couple, glacier=None, clear=None, profile=None, origins=None,
               trail_dist=None, main=True, hard_m=None):
    """route : (n,2) L93 ; z : (n,) ou None ; glacier, clear : f(xy) -> bool array ;
    trail_dist : f(xy) -> m jusqu'au sentier OSM le plus proche ; main : itineraire donne comme dans le profil ;
    hard_m : metres sur un sentier OSM au-dela du profil, lus sur la couche et pas sur l'etiquette.
    ok = None quand le controle n'est pas evaluable"""
    T = THRESH
    profile = profile or {}
    origins = origins or ["offtrail"] * len(route)
    smax, run = _slope_rule(profile)
    res = []
    dens, dd = geo.sampled(route, 5.0)
    start = geo.to93(*couple["start_lonlat"])[0]
    end = geo.to93(*couple["end_lonlat"])[0]

    # sans couche de sentiers (hors edition), un segment droit d'OSM ne se juge pas
    gap = _gap(route, trail_dist)
    ok1 = gap <= T["max_gap_m"]
    if not ok1 and trail_dist is None and any(o.startswith("osm") for o in origins):
        ok1 = None
    res.append(_inv("I1", ok1, round(gap, 1), T["max_gap_m"]))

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

    # I5 : pente, sur le hors sentier d'un itineraire donne comme dans le profil
    sl = np.where(off_trail(route, origins, profile)(dens, dd), slope_deg(dens, mnt), np.nan)
    rr = runs_over(sl > smax, dd)
    longest = max(rr) if rr else 0.0
    res.append(_inv("I5", longest <= run if main else None,
                    dict(suite_max_m=round(longest), total_m=round(sum(rr)),
                         pente_max=round(float(np.nanmax(sl))) if np.isfinite(sl).any() else None),
                    dict(pente=smax, suite_m=run)))

    # I6 : glacier hors profil, abords du depart et de l'arrivee a part. I8 : part annoncee
    if glacier is None:
        res.append(_inv("I6", None, None, None))
    else:
        ice = glacier(dens)
        m = 5.0 * float((ice & ~clear(dens)).sum() if clear is not None else ice.sum())
        judged = main and not profile.get("glacier")
        res.append(_inv("I6", m <= GLACIER_TOUCH_M if judged else None, round(m), GLACIER_TOUCH_M if judged else "info"))
        told = props.get("glacier_pct")
        pct = 100.0 * float(np.mean(ice))
        res.append(_inv("I8", None if told is None else abs(told - pct) <= T["glacier_tol_pct"],
                        dict(annonce=told, mesure=round(pct, 1)), T["glacier_tol_pct"]))

    st = float(np.hypot(*(start - end)))
    ln = geo.length(route)
    ratio = ln / max(st, 1.0)
    res.append(_inv("I7", ratio <= T["detour_max"] and ln >= st - 1, round(ratio, 2), T["detour_max"]))
    told = props.get("distance_km")
    tol = max(T["dist_tol_frac"] * ln, T["dist_tol_abs_m"])
    res.append(_inv("I9", None if told is None else abs(1000 * told - ln) <= tol,
                    dict(annonce=told, geometrie=round(ln / 1000, 2)), round(tol)))
    # I10 : cotation et via ferrata hors profil sur un itineraire donne comme dans le profil
    over = beyond_m(route, origins, profile)
    res.append(_inv("I10", not any(over.values()) if main else None, over, 0))
    res.append(_inv("I11", hard_m < HARD_TRAIL_M if main and hard_m is not None else None,
                    None if hard_m is None else round(hard_m), HARD_TRAIL_M))
    # I12 : rien de ce qui est trace n'echappe aux autres controles
    blind = dict(sans_altitude=int((~np.isfinite(zz)).sum()),
                 sans_origine_m=round(float(np.hypot(*np.diff(route, axis=0).T)[[o not in ORIGINS for o in origins[1:]]].sum())))
    res.append(_inv("I12", not any(blind.values()), blind, 0))
    return sorted(res, key=lambda i: int(i["id"][1:]))


def evaluate(route, z, props, couple, ref, mnt, glacier=None, clear=None, profile=None, origins=None,
             trail_dist=None, main=True, hours=None, hard_m=None):
    """hours : durees de marche du modele de l'app (itineraire, trace), pour opt_gap"""
    profile = profile or {}
    origins = origins or ["offtrail"] * len(route)
    out = similarity(route, ref)
    out["invariants"] = invariants(route, z, props, mnt, couple, glacier, clear, profile, origins, trail_dist, main, hard_m)
    smax, run = _slope_rule(profile)
    out.update(danger(route, mnt, smax, off_trail(route, origins, profile), run))
    # l'ancien drapeau, sentiers compris, reste publie pendant une version
    out["dangereux_ancien"] = danger(route, mnt, THRESH["smax_deg"])["dangereux"]
    # la trace humaine n'a pas d'origine : a plus de 15 m d'un sentier du profil elle compte hors sentier
    human = danger(ref, mnt, smax, None if trail_dist is None else lambda xy, s: trail_dist(xy) > REF_TRAIL_M, run)
    out.update(dangereux_ref=human["dangereux"], masque_ref_m=human["masque_m"], falaise_ref_m=human["falaise_m"])
    out.update(worst_case(route, ref, mnt))
    kinds = np.array(["osm" if o.startswith("osm") else o for o in origins])
    step = np.r_[0, np.hypot(*np.diff(route, axis=0).T)]
    out["troncons_m"] = {k: round(float(step[kinds == k].sum())) for k in ("osm", "gpx", "offtrail", "via_ferrata")}
    out["dplus_route_m"] = geo.dplus_hyst(mnt.z(_rs(route, 5.0)), 5.0)
    out["dplus_ref_m"] = geo.dplus_hyst(mnt.z(_rs(ref, 5.0)), 5.0)
    # 1 = aussi rapide que la trace humaine, avec le modele de l'app
    out["opt_gap"] = hours[0] / hours[1] if hours and hours[1] else None
    return out
