# pente et profil : murs hors sentier au-dela de ce que le profil accepte, releve des passages raides

import numpy as np
from scipy.ndimage import distance_transform_edt

from alpineroute.config import (
    ALPINE_FREE_DEG, ALPINE_LIMIT_DEG, CLIMB_LIMIT_DEG, CLIMB_STEP_M, ENDPOINT_CLEAR_M, NODATA_VALUE,
    SLOPE_LIMIT_DEG, STEEP_DEG, STEEP_GAP_M,
)


def slope_limits(profile):
    """(pente libre, pente des ressauts courts) hors sentier, en deg. Au-dela de la 2e : mur."""
    if profile is None or getattr(profile, "activity", "hiking") == "alpinism":
        return ALPINE_FREE_DEG, ALPINE_LIMIT_DEG
    if getattr(profile, "climbing", False):
        return STEEP_DEG, CLIMB_LIMIT_DEG
    limit = SLOPE_LIMIT_DEG[getattr(profile, "max_grade", 4)]
    return limit, limit


def _thicker_than(mask, size_px):
    """Coeur des zones de mask qu'on ne traverse pas en size_px ou moins."""
    if not mask.any() or mask.all():
        return mask.copy()
    # distance a la premiere cellule praticable : une bande large de w culmine a w / 2
    return distance_transform_edt(np.pad(mask, 1, mode="edge"))[1:-1, 1:-1] > size_px / 2 + 0.5


def open_ends(walls, endpoints, resolution):
    """Rouvre les abords du depart et de l'arrivee."""
    n = int(ENDPOINT_CLEAR_M / resolution)
    for r, c in endpoints:
        r0, c0 = max(r - n, 0), max(c - n, 0)
        sub = walls[r0:r + n + 1, c0:c + n + 1]
        rr, cc = np.ogrid[r0:r0 + sub.shape[0], c0:c0 + sub.shape[1]]
        sub[(rr - r) ** 2 + (cc - c) ** 2 <= n * n] = False
    return walls


def steep_walls(slope, profile, resolution, on_trail=None, endpoints=()):
    """Cellules fermees par la pente. Un sentier connu reste ouvert, les abords du depart et de
    l'arrivee aussi (on y est deja). Sans profil : les limites de l'alpinisme."""
    free, limit = slope_limits(profile)
    walls = slope > limit
    if limit > free:
        walls |= _thicker_than(slope > free, CLIMB_STEP_M / resolution)
    if on_trail is not None:
        walls &= ~on_trail
    return open_ends(walls, endpoints, resolution)


def _runs(flag):
    """[(debut, fin exclue)] des suites de True."""
    edges = np.flatnonzero(np.diff(np.r_[0, flag.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def steep_passages(path, slope, limit_deg, resolution, on_trail=None):
    """Troncons d'un chemin de la grille au-dela de limit_deg."""
    r, c = path[:, 0], path[:, 1]
    s = np.where(slope[r, c] == NODATA_VALUE, 0, slope[r, c])
    km = np.r_[0, np.cumsum(np.hypot(np.diff(r), np.diff(c)))] * resolution / 1000
    return passages_along(km, s, limit_deg, np.zeros(len(r), bool) if on_trail is None else on_trail[r, c])


def passages_along(km, s, limit_deg, trail):
    """Troncons au-dela de limit_deg, sur sentier ou non. km, s, trail : abscisse, pente et sentier par point.
    -> [{from_km, to_km, length_m, max_deg, on_trail, very_steep: [[from_km, to_km]]}]"""
    def span(a, b):
        return float(km[a]), float(km[min(b, len(km) - 1)])

    out = []
    for kind in (False, True):
        groups = []
        for a, b in _runs((s > limit_deg) & (trail == kind)):
            # quelques metres de repit ne coupent pas un passage en deux
            if groups and km[a] - span(*groups[-1])[1] <= STEEP_GAP_M / 1000 and (trail[groups[-1][1]:a] == kind).all():
                groups[-1] = (groups[-1][0], b)
            else:
                groups.append((a, b))
        for a, b in groups:
            x0, x1 = span(a, b)
            top = float(s[a:b].max())
            if (x1 - x0) * 1000 < STEEP_GAP_M and top <= ALPINE_FREE_DEG:
                continue        # un bloc, pas un passage
            out.append({"from_km": round(x0, 4), "to_km": round(x1, 4), "length_m": round((x1 - x0) * 1000),
                        "max_deg": round(top), "on_trail": kind,
                        "very_steep": [[round(v, 4) for v in span(a + i, a + j)]
                                       for i, j in _runs(s[a:b] > ALPINE_FREE_DEG)]})
    return sorted(out, key=lambda x: x["from_km"])
