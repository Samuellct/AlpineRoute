# critere d'ouverture d'une classe : moyenne (wilson) + pire cas + echecs dangereux a part
# une classe s'ouvre au hors-sentier calcule seulement si tout est vert, jamais a la main

import math

import numpy as np
from scipy.spatial import cKDTree

# geo (gpxpy, rasterio) importe dans les fonctions : le juge de la CI n'a que scipy

MIN_COUPLES = 30          # 30 a 40 couples par classe (choix de l'auteur)
WILSON_MIN = 0.70
STEEP_DEG = 35.0          # pire cas : troncons de reference plus raides que ca
STEEP_MAX_DEV_M = 78.0    # P90 de l'ecart entre deux humains hors reseau
CLIFF_DEG = 60.0
CLIFF_RUN_M = 5.0
MASK_RUN_M = 20.0
OPT_GAP_RANGE = (0.85, 1.15)
OPT_GAP_MAX = 1.5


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


def danger(route, mnt, smax=45.0):
    """echec dangereux : > 20 m au-dela de la pente max du profil, ou contact d'une falaise
    (>= 60 deg sur >= 5 m), pente a l'echelle 6 m comme I5"""
    from bench import geo
    from bench.metrics import slope_deg
    dens = geo.densify(route, 1.0) if len(route) > 1 else route
    d = geo.cum(dens)
    sl = slope_deg(dens, mnt)
    masque = max(_runs(sl > smax, d) or [0.0])
    falaise = max(_runs(sl >= CLIFF_DEG, d) or [0.0])
    return dict(dangereux=bool(masque > MASK_RUN_M or falaise >= CLIFF_RUN_M),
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


def class_summary(rows):
    """par classe : effectif, passes, borne de Wilson, pire cas, echecs dangereux, ouvrable ?"""
    out = {}
    for cl in sorted({r["classe"] for r in rows}):
        rs = [r for r in rows if r["classe"] == cl and "erreur" not in r]
        n_tot = sum(1 for r in rows if r["classe"] == cl)
        k = sum(1 for r in rs if r.get("passe"))
        lb = wilson_lower(k, n_tot)
        dang = sum(1 for r in rs if r.get("dangereux"))
        pires = [r["ecart_raide_m"] for r in rs if r.get("ecart_raide_m") is not None]
        pire_ko = sum(1 for r in rs if r.get("pire_cas_ok") is False)
        inv_ko = sum(1 for r in rs if any(i["ok"] is False for i in r.get("invariants", [])))
        gaps = [r["opt_gap"] for r in rs if r.get("opt_gap") is not None]
        gap_med = float(np.median(gaps)) if gaps else None
        raisons = []
        if n_tot < MIN_COUPLES:
            raisons.append(f"{n_tot} couples < {MIN_COUPLES}")
        if lb < WILSON_MIN:
            raisons.append(f"Wilson {lb:.2f} < {WILSON_MIN}")
        if dang:
            raisons.append(f"{dang} echec(s) dangereux")
        if pire_ko:
            raisons.append(f"pire cas > {STEEP_MAX_DEV_M:.0f} m sur {pire_ko} couple(s)")
        if inv_ko:
            raisons.append(f"invariants en echec sur {inv_ko} couple(s)")
        if gap_med is None or not (OPT_GAP_RANGE[0] <= gap_med <= OPT_GAP_RANGE[1]) or max(gaps) > OPT_GAP_MAX:
            raisons.append("opt_gap hors bornes")
        out[cl] = dict(n=n_tot, passes=k, wilson=round(lb, 3), dangereux=dang,
                       pire_cas_max_m=max(pires) if pires else None, pire_cas_ko=pire_ko,
                       opt_gap_median=None if gap_med is None else round(gap_med, 2),
                       ouvrable=not raisons, raisons=raisons)
    return out
