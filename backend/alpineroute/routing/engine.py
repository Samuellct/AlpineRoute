# moteur de plus court chemin compile (numba) sur la grille : le MNT est le graphe, rien n'est construit
# le verrou python est relache pendant la recherche, plusieurs calculs avancent en meme temps

import math

import numpy as np
from numba import njit

from alpineroute.config import (
    FLAT_SPEED_KMH, STEEP_WALK_DEG, VERTICAL_SPEED_DOWN_MH, VERTICAL_SPEED_UP_MH, WALK_SLOPE, WALK_SLOPE_SQ,
)


def neighborhood(k):
    """Deplacements (dr, dc) : 8 voisins, ou 16 avec les sauts de cavalier (plus de directions)."""
    n = {8: 1, 16: 2}[k]
    return np.array([(r, c) for r in range(-n, n + 1) for c in range(-n, n + 1)
                     if math.gcd(r, c) == 1], dtype=np.int64)


@njit(cache=True, nogil=True)
def pace(g):
    """Allure relative (1 = plat) pour une pente de marche signee g = dz/dist."""
    t = math.degrees(math.atan(g))
    a = math.exp(WALK_SLOPE * t + WALK_SLOPE_SQ * t * t)
    if abs(t) > STEEP_WALK_DEG:
        # le raide se gravit (ou se descend) a vitesse verticale constante
        a = min(a, abs(g) * FLAT_SPEED_KMH * 1000.0 / (VERTICAL_SPEED_UP_MH if g > 0 else VERTICAL_SPEED_DOWN_MH))
    return a


# allure la plus rapide possible (legere descente), borne basse de A*
MIN_PACE = math.exp(-WALK_SLOPE ** 2 / (4 * WALK_SLOPE_SQ))


# a duree egale, le plus court : sur un versant regulier et raide, monter droit ou en biais coute le meme temps et
# l'arrondi du processeur choisissait
TIE_S_PER_M = 1e-3      # 0,1 % de l'allure a plat ; moins se perdait dans l'arrondi en simple precision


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
            nd = du + step[k] * (m * pace((z[r2, c2] - z[r, c]) / step[k]) + TIE_S_PER_M)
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
    return dist[er, ec], _walk_back(came, offs, er, ec)


@njit(cache=True, nogil=True)
def _walk_back(came, offs, er, ec):
    """Chemin de la source a (er, ec), relu dans les directions d'arrivee."""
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
    return path


@njit(cache=True, nogil=True)
def _turn_costs(offs, half_turn):
    """Cout pour passer d'un cap a l'autre : 0 tout droit, half_turn pour un demi-tour."""
    K = offs.shape[0]
    out = np.empty((K, K))
    for a in range(K):
        for b in range(K):
            dot = offs[a, 0] * offs[b, 0] + offs[a, 1] * offs[b, 1]
            n = math.hypot(offs[a, 0], offs[a, 1]) * math.hypot(offs[b, 0], offs[b, 1])
            out[a, b] = half_turn * (1 - dot / n) / 2
    return out


@njit(cache=True, nogil=True)
def _search_turns(z, mult, res, sr, sc, er, ec, offs, hmin, half_turn_s):
    """_search dont l'etat garde le cap d'arrivee, pour qu'un virage coute du temps.
    Seules les cellules ouvertes ont des etats : 6 octets par cap."""
    H, W = mult.shape
    K = offs.shape[0]
    ids = np.full((H, W), -1, dtype=np.int32)
    n_open = 0
    for r in range(H):
        for c in range(W):
            if mult[r, c] < np.inf:
                ids[r, c] = n_open
                n_open += 1
    cells = np.empty(n_open, dtype=np.int64)
    for r in range(H):
        for c in range(W):
            if ids[r, c] >= 0:
                cells[ids[r, c]] = r * W + c
    empty = np.empty((0, 2), dtype=np.int64)
    if ids[sr, sc] < 0 or ids[er, ec] < 0:
        return np.inf, empty
    dist = np.full(n_open * K, np.float32(np.inf), dtype=np.float32)
    prev = np.full(n_open * K, -1, dtype=np.int8)
    done = np.zeros(n_open * K, dtype=np.bool_)
    best = np.full(n_open, np.float32(np.inf), dtype=np.float32)
    turn = _turn_costs(offs, 1.0)
    step = np.empty(K)
    for k in range(K):
        step[k] = res * math.hypot(offs[k, 0], offs[k, 1])
    # tas en 32 bits : il grossit bien plus que la grille
    hk = np.empty(1 << 16, dtype=np.float32)
    hv = np.empty(1 << 16, dtype=np.int32)
    n, last = 0, -1
    r, c, k0, d0 = sr, sc, -1, 0.0      # depart : tous les caps, sans virage
    while True:
        for k in range(K):
            r2, c2 = r + offs[k, 0], c + offs[k, 1]
            if r2 < 0 or r2 >= H or c2 < 0 or c2 >= W or ids[r2, c2] < 0:
                continue
            v = ids[r2, c2] * K + k
            if done[v]:
                continue
            m = _mean_mult(mult, r, c, offs[k, 0], offs[k, 1])
            if not m < np.inf:
                continue
            nd = d0 + step[k] * (m * pace((z[r2, c2] - z[r, c]) / step[k]) + TIE_S_PER_M)
            if k0 >= 0:
                nd += half_turn_s[r, c] * turn[k0, k]
            # tourner sur place depuis le meilleur cap coute au plus un demi-tour : au-dela, inutile
            if nd < dist[v] and nd < best[ids[r2, c2]] + half_turn_s[r2, c2]:
                dist[v] = nd
                prev[v] = k0
                best[ids[r2, c2]] = min(best[ids[r2, c2]], nd)
                if n == hk.size:
                    hk = np.concatenate((hk, np.empty(n // 2, dtype=np.float32)))
                    hv = np.concatenate((hv, np.empty(n // 2, dtype=np.int32)))
                _push(hk, hv, n, np.float32(nd + hmin * res * math.hypot(r2 - er, c2 - ec)), np.int32(v))
                n += 1
        while n > 0:
            u = hv[0]
            n -= 1
            _pop(hk, hv, n)
            if not done[u]:
                break
        else:
            return np.inf, empty
        done[u] = True
        k0, d0 = u % K, dist[u]
        r, c = cells[u // K] // W, cells[u // K] % W
        if r == er and c == ec:
            last = u
            break
    m, u = 1, last
    while True:         # longueur, puis chemin
        m += 1
        p = prev[u]
        if p < 0:
            break
        r, c = cells[u // K] // W - offs[u % K, 0], cells[u // K] % W - offs[u % K, 1]
        u = ids[r, c] * K + p
    path = np.empty((m, 2), dtype=np.int64)
    u = last
    for i in range(m - 1, 0, -1):
        r, c = cells[u // K] // W, cells[u // K] % W
        path[i, 0], path[i, 1] = r, c
        r, c = r - offs[u % K, 0], c - offs[u % K, 1]
        path[i - 1, 0], path[i - 1, 1] = r, c
        if prev[u] >= 0:
            u = ids[r, c] * K + prev[u]
    return dist[last], path


@njit(cache=True, nogil=True)
def _flood(z, mult, res, sr, sc, sign, offs):
    """Dijkstra sans arrivee. sign = -1 : durees de chaque cellule vers la source."""
    H, W = mult.shape
    dist = np.full((H, W), np.inf)
    came = np.full((H, W), -1, dtype=np.int8)
    done = np.zeros((H, W), dtype=np.bool_)
    hk = np.empty(1 << 16, dtype=np.float64)
    hv = np.empty(1 << 16, dtype=np.int64)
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
        for k in range(offs.shape[0]):
            dr, dc = offs[k, 0], offs[k, 1]
            r2, c2 = r + dr, c + dc
            if r2 < 0 or r2 >= H or c2 < 0 or c2 >= W or done[r2, c2]:
                continue
            m = _mean_mult(mult, r, c, dr, dc)
            if not m < np.inf:
                continue
            step = res * math.sqrt(dr * dr + dc * dc)
            nd = dist[r, c] + step * m * pace(sign * (z[r2, c2] - z[r, c]) / step)
            if nd < dist[r2, c2]:
                dist[r2, c2] = nd
                came[r2, c2] = k
                if n == hk.size:
                    hk = np.concatenate((hk, np.empty(n, dtype=np.float64)))
                    hv = np.concatenate((hv, np.empty(n, dtype=np.int64)))
                _push(hk, hv, n, nd, r2 * W + c2)
                n += 1
    return dist, came


@njit(cache=True, nogil=True)
def _min_finite(a):
    m = np.inf
    for v in a.flat:
        if v < m:
            m = v
    return m


def _grids(dem, mult, *points):
    z = np.ascontiguousarray(dem, dtype=np.float32)
    m = np.ascontiguousarray(mult, dtype=np.float32)
    for r, c in points:    # le code compile ne verifie pas les indices
        if not (0 <= r < m.shape[0] and 0 <= c < m.shape[1]) or z.shape != m.shape:
            raise ValueError(f"point ({r}, {c}) hors de la grille {m.shape}")
    return z, m


def shortest_path(dem, mult, start_rc, end_rc, resolution, connectivity=8):
    """A* de start a end. mult : s/m a plat (inf = mur). -> (secondes, chemin (n, 2)), chemin vide si murs."""
    z, m = _grids(dem, mult, start_rc, end_rc)
    low = _min_finite(m)
    if not np.isfinite(low):
        return np.inf, np.empty((0, 2), dtype=np.int64)
    # marge sous la borne, sinon l'arrondi peut fermer une cellule trop tot
    return _search(z, m, float(resolution), int(start_rc[0]), int(start_rc[1]), int(end_rc[0]), int(end_rc[1]),
                   neighborhood(connectivity), float(low) * MIN_PACE * 0.999)


def shortest_path_turns(dem, mult, start_rc, end_rc, resolution, half_turn_s):
    """shortest_path a 16 directions, ou tourner coute du temps : lacets larges en pente raide.
    half_turn_s : secondes d'un demi-tour, par cellule.
    Environ 100 octets par cellule ouverte, a borner par l'appelant."""
    z, m = _grids(dem, mult, start_rc, end_rc)
    low = _min_finite(m)
    if not np.isfinite(low):
        return np.inf, np.empty((0, 2), dtype=np.int64)
    return _search_turns(z, m, float(resolution), int(start_rc[0]), int(start_rc[1]), int(end_rc[0]), int(end_rc[1]),
                         neighborhood(16), float(low) * MIN_PACE * 0.999, np.ascontiguousarray(half_turn_s, dtype=np.float32))


def flood(dem, mult, rc, resolution, backward=False):
    """Durees (s) de rc vers toutes les cellules, ou de toutes les cellules vers rc si backward.
    -> (secondes, inf si inaccessible ; directions pour path_to)"""
    z, m = _grids(dem, mult, rc)
    return _flood(z, m, float(resolution), int(rc[0]), int(rc[1]), -1.0 if backward else 1.0, neighborhood(8))


def path_to(came, rc, backward=False):
    """Chemin (n, 2) entre la source de flood et rc, dans le sens de la marche."""
    path = _walk_back(came, neighborhood(8), int(rc[0]), int(rc[1]))
    return path[::-1] if backward else path


def warm_up():
    """Compile le noyau et le met en cache."""
    flat = np.zeros((4, 4), dtype=np.float32)
    shortest_path(flat, flat + 1, (0, 0), (3, 3), 1.0)
    shortest_path_turns(flat, flat + 1, (0, 0), (3, 3), 1.0, flat + 10)
    path_to(flood(flat, flat + 1, (0, 0), 1.0)[1], (3, 3))
