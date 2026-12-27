# moteur de plus court chemin compile (numba) sur la grille : le MNT est le graphe, rien n'est construit
# le verrou python est relache pendant la recherche, plusieurs calculs avancent en meme temps

import math

import numpy as np
from numba import njit

from alpineroute.config import (
    GRADIENT_CLIP, STEEP_FULL_DEG, STEEP_MAX_MULTIPLIER, STEEP_ONSET_DEG,
    TOBLER_OPTIMAL_GRADIENT,
)


def neighborhood(k):
    """Deplacements (dr, dc) : 8 voisins, ou 16 avec les sauts de cavalier (plus de directions)."""
    n = {8: 1, 16: 2}[k]
    return np.array([(r, c) for r in range(-n, n + 1) for c in range(-n, n + 1)
                     if math.gcd(r, c) == 1], dtype=np.int64)


@njit(cache=True, nogil=True)
def pace(g):
    """Allure relative (1 = plat) pour une pente de marche signee g = dz/dist."""
    g = min(max(g, -GRADIENT_CLIP), GRADIENT_CLIP)
    c = math.exp(3.5 * (abs(g + TOBLER_OPTIMAL_GRADIENT) - TOBLER_OPTIMAL_GRADIENT))
    c = min(c, 600.0 * math.exp(-3.5 * TOBLER_OPTIMAL_GRADIENT))   # vitesse plancher 0,01 km/h
    deg = math.degrees(math.atan(abs(g)))
    if deg > STEEP_ONSET_DEG:
        c *= 1.0 + (STEEP_MAX_MULTIPLIER - 1.0) * min(
            (deg - STEEP_ONSET_DEG) / (STEEP_FULL_DEG - STEEP_ONSET_DEG), 1.0)
    return c


# pas le moins cher possible, borne basse de A*
MIN_PACE = math.exp(-3.5 * TOBLER_OPTIMAL_GRADIENT)


@njit(cache=True, nogil=True)
def _mean_mult(mult, r, c, dr, dc):
    """Multiplicateur moyen le long du pas, inf si une cellule traversee est un mur."""
    a, b = mult[r, c], mult[r + dr, c + dc]
    if abs(dr) + abs(dc) < 3:
        return 0.5 * (a + b)
    # cavalier : le milieu est a cheval sur 2 cellules, la plus chere compte
    if abs(dr) == 2:
        m = max(mult[r + dr // 2, c], mult[r + dr // 2, c + dc])
    else:
        m = max(mult[r, c + dc // 2], mult[r + dr, c + dc // 2])
    return 0.25 * (a + b) + 0.5 * m


@njit(cache=True, nogil=True)
def _push(hk, hv, n, key, val):
    i = n
    while i > 0:
        p = (i - 1) >> 1
        if hk[p] <= key:
            break
        hk[i] = hk[p]
        hv[i] = hv[p]
        i = p
    hk[i] = key
    hv[i] = val


@njit(cache=True, nogil=True)
def _pop(hk, hv, n):
    """Remet le tas en ordre apres lecture de la racine ; n = taille une fois la racine sortie."""
    key, val = hk[n], hv[n]
    i = 0
    while True:
        c = 2 * i + 1
        if c >= n:
            break
        if c + 1 < n and hk[c + 1] < hk[c]:
            c += 1
        if hk[c] >= key:
            break
        hk[i] = hk[c]
        hv[i] = hv[c]
        i = c
    hk[i] = key
    hv[i] = val


@njit(cache=True, nogil=True)
def _search(z, mult, res, sr, sc, er, ec, offs, hmin):
    H, W = mult.shape
    K = offs.shape[0]
    dist = np.full((H, W), np.inf)
    came = np.full((H, W), -1, dtype=np.int8)     # direction d'arrivee
    done = np.zeros((H, W), dtype=np.bool_)
    hk = np.empty(1 << 16, dtype=np.float64)
    hv = np.empty(1 << 16, dtype=np.int64)
    step = np.empty(K)
    for k in range(K):
        step[k] = res * math.sqrt(offs[k, 0] ** 2 + offs[k, 1] ** 2)
    dist[sr, sc] = 0.0
    hk[0] = 0.0
    hv[0] = sr * W + sc
    n = 1
    while n > 0:
        u = hv[0]
        n -= 1
        _pop(hk, hv, n)
        r, c = u // W, u % W
        if done[r, c]:
            continue
        done[r, c] = True
        if r == er and c == ec:
            break
        du = dist[r, c]
        for k in range(K):
            dr, dc = offs[k, 0], offs[k, 1]
            r2, c2 = r + dr, c + dc
            if r2 < 0 or r2 >= H or c2 < 0 or c2 >= W or done[r2, c2]:
                continue
            m = _mean_mult(mult, r, c, dr, dc)
            if not m < np.inf:
                continue
            nd = du + step[k] * m * pace((z[r2, c2] - z[r, c]) / step[k])
            if nd < dist[r2, c2]:
                dist[r2, c2] = nd
                came[r2, c2] = k
                if n == hk.size:
                    hk = np.concatenate((hk, np.empty(n, dtype=np.float64)))
                    hv = np.concatenate((hv, np.empty(n, dtype=np.int64)))
                _push(hk, hv, n, nd + hmin * res * math.sqrt((r2 - er) ** 2 + (c2 - ec) ** 2), r2 * W + c2)
                n += 1
    if not done[er, ec]:
        return np.inf, np.empty((0, 2), dtype=np.int64)
    n = 1
    r, c = er, ec
    while came[r, c] >= 0:
        k = came[r, c]
        r, c = r - offs[k, 0], c - offs[k, 1]
        n += 1
    path = np.empty((n, 2), dtype=np.int64)
    r, c = er, ec
    for i in range(n - 1, -1, -1):
        path[i, 0], path[i, 1] = r, c
        k = came[r, c]
        if k >= 0:
            r, c = r - offs[k, 0], c - offs[k, 1]
    return dist[er, ec], path


@njit(cache=True, nogil=True)
def _min_finite(a):
    m = np.inf
    for v in a.flat:
        if v < m:
            m = v
    return m


def shortest_path(dem, mult, start_rc, end_rc, resolution, connectivity=8):
    """A* de start a end. mult : cout par metre hors pente (inf = mur). -> (cout, chemin (n, 2)), chemin vide si murs."""
    z = np.ascontiguousarray(dem, dtype=np.float32)
    m = np.ascontiguousarray(mult, dtype=np.float32)
    for r, c in (start_rc, end_rc):    # le code compile ne verifie pas les indices
        if not (0 <= r < m.shape[0] and 0 <= c < m.shape[1]) or z.shape != m.shape:
            raise ValueError(f"point ({r}, {c}) hors de la grille {m.shape}")
    low = _min_finite(m)
    if not np.isfinite(low):
        return np.inf, np.empty((0, 2), dtype=np.int64)
    # marge sous la borne, sinon l'arrondi peut fermer une cellule trop tot
    return _search(z, m, float(resolution), int(start_rc[0]), int(start_rc[1]), int(end_rc[0]), int(end_rc[1]),
                   neighborhood(connectivity), float(low) * MIN_PACE * 0.999)


def warm_up():
    """Compile le noyau et le met en cache."""
    flat = np.zeros((4, 4), dtype=np.float32)
    shortest_path(flat, flat + 1, (0, 0), (3, 3), 1.0)
