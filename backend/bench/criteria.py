# critere d'ouverture d'un type de terrain : validite, danger, ressemblance rapportee au taux entre humains
# un type s'ouvre seulement si tout est vert, jamais a la main

import math

import numpy as np
from scipy.spatial import cKDTree

# geo (gpxpy, rasterio) importe dans les fonctions : le juge de la CI n'a que scipy

MIN_COUPLES = 30          # 30 a 40 couples par classe (choix de l'auteur)
STEEP_DEG = 35.0          # pire cas : troncons de reference plus raides que ca
STEEP_MAX_DEV_M = 78.0    # P90 de l'ecart entre deux humains hors reseau
CLIFF_DEG = 60.0
CLIFF_RUN_M = 5.0
MASK_RUN_M = 20.0
WIDE_CI = 0.5             # intervalle humain plus large : le seuil ne filtre presque rien
# type de terrain d'un couple : part de la trace humaine a plus de 30 m d'un sentier OSM
STRATA = ("sentier", "mixte", "hors sentier")
MARGIN = 0.10             # marge sous la borne basse du taux entre humains (choix de l'auteur)


def stratum(off_share):
    return STRATA[0] if off_share < 0.1 else STRATA[1] if off_share < 0.3 else STRATA[2]


def wilson_lower(k, n, z=1.96):
    """borne basse de Wilson a 95 % ; 18/20 -> 0.699, d'ou 19/20 ou 30+ couples"""
    if n == 0:
        return 0.0
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    marge = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - marge) / den


def _runs(flag, d):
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


def danger(route, mnt, smax=45.0, off=None, run=MASK_RUN_M):
    """echec dangereux : > 20 m (run) au-dela de la pente du profil, ou contact d'une falaise
    (>= 60 deg sur >= 5 m), pente a l'echelle 6 m comme I5.
    off(xy, abscisses) -> points hors sentier, les seuls comptes ; None = tout le trace"""
    from bench import geo
    from bench.metrics import slope_deg
    dens = geo.densify(route, 1.0) if len(route) > 1 else route
    d = geo.cum(dens)
    sl = slope_deg(dens, mnt)
    on = np.ones(len(d), bool) if off is None else off(dens, d)
    masque = max(_runs((sl > smax) & on, d) or [0.0])
    falaise = max(_runs((sl >= CLIFF_DEG) & on, d) or [0.0])
    return dict(dangereux=bool(masque > run or falaise >= CLIFF_RUN_M),
                masque_m=round(masque), falaise_m=round(falaise))


def worst_case(route, ref, mnt):
    """ecart max de la route aux points de la trace sur terrain > 35 deg (None si rien de raide)"""
    from bench import geo
    from bench.metrics import slope_deg
    r = geo.densify(ref, 5.0) if len(ref) > 1 else ref
    steep = slope_deg(r, mnt) > STEEP_DEG
    if not steep.any():
        return dict(raide_m=0, ecart_raide_m=None, pire_cas_ok=True)
    p = geo.densify(route, 2.0) if len(route) > 1 else route
    dev, _ = cKDTree(p).query(r[steep])
    worst = float(dev.max())
    return dict(raide_m=int(steep.sum() * 5), ecart_raide_m=round(worst), pire_cas_ok=worst <= STEEP_MAX_DEV_M)


def worse_than_human(row):
    """Danger que la trace humaine du meme couple n'a pas pris."""
    return bool(row.get("dangereux")
                and (row.get("masque_m", 0) > row.get("masque_ref_m", 0) + MASK_RUN_M
                     or row.get("falaise_m", 0) >= row.get("falaise_ref_m", 0) + CLIFF_RUN_M))


def failures(row):
    """Controles de validite en echec."""
    return [i["id"] for i in row.get("invariants", []) if i["ok"] is False]


def strata_summary(rows, human):
    """par type de terrain : effectif, reussites, borne de Wilson, seuil humain, dangers, ouvrable ?
    human : le bloc strata de results/human.json"""
    out = {}
    for name in STRATA:
        rs = [r for r in rows if r.get("terrain") == name]
        if not rs:
            continue
        inside = [r for r in rs if not r.get("hors_profil")]
        k = sum(1 for r in inside if r.get("passe"))
        low = wilson_lower(k, len(rs))
        h = human.get(name) or {}
        dang = [r["id"] for r in rs if worse_than_human(r)]
        broken = [r["id"] for r in rs if failures(r)]
        gaps = [r["opt_gap"] for r in rs if r.get("opt_gap") is not None]
        why = []
        if len(rs) < MIN_COUPLES:
            why.append(f"{len(rs)} couples < {MIN_COUPLES}")
        if h.get("threshold") is None:
            why.append("taux entre humains inconnu")
        elif low < h["threshold"]:
            why.append(f"borne basse {low:.2f} < {h['threshold']:.2f}")
        if dang:
            why.append(f"{len(dang)} echec(s) dangereux")
        if broken:
            why.append(f"validite en echec sur {len(broken)} couple(s)")
        out[name] = dict(n=len(rs), passes=k, passes_hors_profil=sum(1 for r in rs if r.get("hors_profil") and r.get("passe")),
                         wilson=round(low, 3), human=h.get("rate"), human_ci95=h.get("ci95"), threshold=h.get("threshold"),
                         weak_threshold=bool(h.get("ci95")) and h["ci95"][1] - h["ci95"][0] > WIDE_CI,
                         dangereux=dang, invalides=broken,
                         opt_gap_median=round(float(np.median(gaps)), 2) if gaps else None,
                         ouvrable=not why, raisons=why)
    return out
