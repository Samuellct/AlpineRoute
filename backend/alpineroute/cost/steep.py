# pente et profil : murs hors sentier au-dela de ce que le profil accepte, releve des passages raides

import math

import numpy as np
from numba import njit
from scipy.ndimage import maximum_filter1d

from alpineroute.config import (
    ALPINE_FREE_DEG, ALPINE_LIMIT_DEG, CLIMB_LIMIT_DEG, CLIMB_HEIGHT_M, ENDPOINT_CLEAR_M, NODATA_VALUE,
    SLOPE_LIMIT_DEG, STEEP_DEG, STEEP_GAP_M,
)


def slope_limits(profile):
    """(pente libre, pente des ressauts courts) hors sentier, en deg. Au-dela de la 2e : mur."""
    asked = getattr(profile, "max_slope_deg", None)
    if profile is None or getattr(profile, "activity", "hiking") == "alpinism":
        free, limit = asked or ALPINE_FREE_DEG, ALPINE_LIMIT_DEG
    elif getattr(profile, "climbing", False):
        free, limit = asked or STEEP_DEG, CLIMB_LIMIT_DEG
    else:
        free = limit = asked or SLOPE_LIMIT_DEG[getattr(profile, "max_grade", 4)]
    return free, limit if step_height(profile) else free


def step_height(profile):
    """Denivele max d'un ressaut (m), 0 = aucun."""
    asked = getattr(profile, "max_step_m", None)
    return CLIMB_HEIGHT_M if asked is None else asked


@njit(cache=True, nogil=True)
def _slopeward(z, order, mask, up, end):
    """Altitude ou la barre finit, en suivant la ligne de pente depuis chaque cellule de mask, ecrite dans end.
    order : cellules de mask, de la premiere atteinte a la derniere dans ce sens. -> end, dans l'ordre d'order"""
    H, W = z.shape
    sign = 1.0 if up else -1.0
    for u in order:
        r, c = u // W, u % W
        best, r1, c1 = 0.0, -1, -1
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r2, c2 = r + dr, c + dc
                if (dr or dc) and 0 <= r2 < H and 0 <= c2 < W and z[r2, c2] != NODATA_VALUE:
                    g = sign * (z[r2, c2] - z[r, c]) / math.sqrt(dr * dr + dc * dc)
                    if g > best:
                        best, r1, c1 = g, r2, c2
        if r1 < 0:
            end[r, c] = z[r, c]
        elif mask[r1, c1]:
            end[r, c] = end[r1, c1]
        else:
            end[r, c] = 0.5 * (z[r, c] + z[r1, c1])     # le bord passe entre les deux cellules
    return end.ravel()[order]


def _spread(mask, n):
    return maximum_filter1d(maximum_filter1d(mask, 2 * n + 1, axis=0), 2 * n + 1, axis=1)


def high_bars(dem, steep, resolution, height_m=CLIMB_HEIGHT_M):
    """Barres de plus de height_m de denivele dans la ligne de pente, bords compris."""
    if not steep.any():
        return steep
    # une vire de quelques metres ne coupe pas une barre en deux
    n = int(STEEP_GAP_M / 2 / resolution)
    bar = steep | ~_spread(~_spread(steep, n), n) if n else steep
    z = np.ascontiguousarray(dem, dtype=np.float32)
    cells = np.flatnonzero(bar).astype(np.int32)
    order = cells[np.argsort(z.ravel()[cells])]
    work = np.empty(z.shape, dtype=np.float32)      # une seule grille de travail, c'est le pic du calcul
    top = _slopeward(z, order[::-1].copy(), bar, True, work)[::-1]
    height = top - _slopeward(z, order, bar, False, work)
    del work
    tall = np.zeros(z.shape, dtype=bool)
    tall.ravel()[order[height > height_m]] = True
    # et pas de fente d'une cellule entre deux lignes de pente trop hautes
    return _spread(tall, max(int(STEEP_GAP_M / resolution), 1)) & bar


@njit(cache=True, nogil=True)
def _drop_distance(z, order, steep):
    """Distance (cellules) jusqu'a la premiere cellule de steep en descendant tout droit, inf sinon."""
    H, W = z.shape
    d = np.full((H, W), np.inf, dtype=np.float32)
    for u in order:
        r, c = u // W, u % W
        if steep[r, c]:
            d[r, c] = 0
            continue
        best, r1, c1 = 0.0, -1, -1
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r2, c2 = r + dr, c + dc
                if (dr or dc) and 0 <= r2 < H and 0 <= c2 < W:
                    g = (z[r, c] - z[r2, c2]) / math.sqrt(dr * dr + dc * dc)
                    if g > best:
                        best, r1, c1 = g, r2, c2
        if r1 >= 0:
            d[r, c] = d[r1, c1] + math.sqrt((r1 - r) ** 2 + (c1 - c) ** 2)
    return d


def above_bar(dem, slope, where, resolution, distance_m):
    """Cellules de where d'ou l'on arrive sur une barre en glissant de moins de distance_m."""
    z = np.ascontiguousarray(dem, dtype=np.float32)
    here = np.flatnonzero(where).astype(np.int32)
    return _drop_distance(z, here[np.argsort(z.ravel()[here])], slope > ALPINE_FREE_DEG) <= distance_m / resolution


def open_ends(walls, endpoints, resolution):
    """Rouvre les abords du depart et de l'arrivee."""
    n = int(ENDPOINT_CLEAR_M / resolution)
    for r, c in endpoints:
        r0, c0 = max(r - n, 0), max(c - n, 0)
        sub = walls[r0:r + n + 1, c0:c + n + 1]
        rr, cc = np.ogrid[r0:r0 + sub.shape[0], c0:c0 + sub.shape[1]]
        sub[(rr - r) ** 2 + (cc - c) ** 2 <= n * n] = False
    return walls


def steep_walls(slope, dem, profile, resolution, on_trail=None, endpoints=()):
    """Cellules fermees par la pente. Un sentier connu reste ouvert, les abords du depart et de
    l'arrivee aussi (on y est deja). Sans profil : les limites de l'alpinisme."""
    free, limit = slope_limits(profile)
    walls = slope > limit
    if limit > free:
        walls |= high_bars(dem, slope > free, resolution, step_height(profile))
    if on_trail is not None:
        walls &= ~on_trail
    return open_ends(walls, endpoints, resolution)


def runs(flag):
    """[(debut, fin exclue)] des suites de True."""
    edges = np.flatnonzero(np.diff(np.r_[0, flag.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def steep_passages(path, slope, dem, limit_deg, resolution, on_trail=None):
    """Troncons d'un chemin de la grille au-dela de limit_deg."""
    r, c = np.rint(path).astype(int).T
    s = np.where(slope[r, c] == NODATA_VALUE, 0, slope[r, c])
    km = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))] * resolution / 1000
    return passages_along(km, s, limit_deg, np.zeros(len(r), bool) if on_trail is None else on_trail[r, c], dem[r, c])


def _rise(z):
    z = z[np.isfinite(z) & (z != NODATA_VALUE)]
    return round(float(np.ptp(z))) if len(z) else None


def passages_along(km, s, limit_deg, trail, z):
    """Troncons au-dela de limit_deg, sur sentier ou non. km, s, trail, z : abscisse, pente, sentier et altitude
    par point. heights_m : denivele de chaque ressaut de very_steep.
    -> [{from_km, to_km, length_m, max_deg, on_trail, very_steep: [[from_km, to_km]], heights_m}]"""
    def span(a, b):
        return float(km[a]), float(km[min(b, len(km) - 1)])

    out = []
    for kind in (False, True):
        groups = []
        for a, b in runs((s > limit_deg) & (trail == kind)):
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
            steps = [(a + i, min(a + j, len(km) - 1)) for i, j in runs(s[a:b] > ALPINE_FREE_DEG)]
            out.append({"from_km": round(x0, 4), "to_km": round(x1, 4), "length_m": round((x1 - x0) * 1000),
                        "max_deg": round(top), "on_trail": kind,
                        "very_steep": [[round(float(km[v]), 4) for v in step] for step in steps],
                        "heights_m": [_rise(z[i:j + 1]) for i, j in steps]})
    return sorted(out, key=lambda x: x["from_km"])
