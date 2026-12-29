# plus court chemin sur la grille, et variantes par penalite du couloir deja pris

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import distance_transform_edt

from alpineroute.config import (
    HALF_TURN_S, PENALTY_BUFFER_M, PENALTY_BUFFER_PX, PENALTY_MULTIPLIER, SMOOTH_M, TURN_DROP_M, TURN_LANE_M, TURN_MAX_CELLS,
    TURN_STEEP_DEG, TURN_STEEP_FACTOR,
)
from alpineroute.cost.steep import above_bar
from alpineroute.routing.engine import shortest_path, shortest_path_turns
from alpineroute.utils import RouteNotFoundError

logger = logging.getLogger(__name__)


def run_pathfinding(dem, mult, start_rc, end_rc, resolution):
    """Chemin le moins cher sur la grille. mult : cout par metre hors pente, inf = mur.
    -> (path_coords, path_cost, elapsed)"""
    t0 = time.time()
    path_cost, path_coords = shortest_path(dem, mult, start_rc, end_rc, resolution)
    dt = time.time() - t0
    if len(path_coords) == 0:
        # murs continus entre les deux points
        raise RouteNotFoundError(f"arrivee inaccessible: {start_rc} -> {end_rc}")
    logger.info("chemin %s -> %s, grille %dx%d a %g m: %d px, cout=%.2f, %.1fs",
                start_rc, end_rc, *mult.shape, resolution, len(path_coords), path_cost, dt)
    return path_coords, path_cost, dt


def corridor(path_coords, shape, buffer_px):
    """Pixels a buffer_px ou moins du trajet. -> (fenetre, masque), la fenetre evite de balayer toute la grille."""
    r, c = path_coords[:, 0], path_coords[:, 1]
    r0, c0 = max(int(r.min()) - buffer_px, 0), max(int(c.min()) - buffer_px, 0)
    r1 = min(int(r.max()) + buffer_px + 1, shape[0])
    c1 = min(int(c.max()) + buffer_px + 1, shape[1])
    off = np.ones((r1 - r0, c1 - c0), dtype=bool)
    off[r - r0, c - c0] = False
    return np.s_[r0:r1, c0:c1], distance_transform_edt(off) <= buffer_px


def _apply_penalty(mult, path_coords, resolution, multiplier=PENALTY_MULTIPLIER, buffer_px=None):
    """Penalise le corridor autour d'un trajet pour forcer des alternatives.
    Modifie mult in-place, ne touche pas aux murs (inf)."""
    if buffer_px is None:
        buffer_px = max(PENALTY_BUFFER_PX, int(PENALTY_BUFFER_M / resolution))
    win, near = corridor(path_coords, mult.shape, buffer_px)
    sub = mult[win]     # vue, on modifie la grille d'origine
    sub[near & np.isfinite(sub)] *= multiplier


def run_alternatives(dem, mult, start_rc, end_rc, resolution, n_alt=0):
    """Meilleur chemin puis n_alt variantes. mult est modifie. -> [(path_coords, path_cost, elapsed), ...]"""
    results = [run_pathfinding(dem, mult, start_rc, end_rc, resolution)]
    for i in range(n_alt):
        _apply_penalty(mult, results[-1][0], resolution)
        # la penalite ne ferme rien : si le premier chemin existe, les suivants aussi
        results.append(run_pathfinding(dem, mult, start_rc, end_rc, resolution))
        logger.info("alternative %d/%d ok", i + 1, n_alt)
    return results


# --- lacets et lissage du trace fin ---

def _turning(dem, slope, mult, path, straight, resolution):
    """Un trace refait a 16 directions, virages comptes, dans une bande autour de lui."""
    win, near = corridor(path, mult.shape, int(TURN_LANE_M / resolution))
    off = np.array([win[0].start, win[1].start])
    lane = np.where(near, mult[win], np.float32(np.inf))
    is_open = np.isfinite(lane)
    n = int(is_open.sum())

    def solve():
        if straight is not None and straight[win][is_open].mean() > 0.5:
            return path     # tout droit presque partout : rien a chercher
        careful = above_bar(dem[win], slope[win], near, resolution, TURN_DROP_M) | (slope[win] > TURN_STEEP_DEG)
        if straight is not None:
            careful |= straight[win]
        half_turn = np.where(careful, np.float32(HALF_TURN_S * TURN_STEEP_FACTOR), np.float32(HALF_TURN_S))
        _, out = shortest_path_turns(dem[win], lane, tuple(path[0] - off), tuple(path[-1] - off), resolution, half_turn)
        return out + off if len(out) else path
    return n, solve


def with_turns(lanes, resolution):
    """lanes : [(mnt, pente, grille de cout, trace, cellules ou l'on monte tout droit ou None)].
    -> les traces avec leurs lacets, ou tels quels si la memoire ne suit pas"""
    t0 = time.time()
    jobs, left = [], TURN_MAX_CELLS
    for lane in lanes:
        n, solve = _turning(*lane, resolution)
        jobs.append(solve if n <= left else None)
        left -= n if n <= left else 0
    if None in jobs:
        logger.info("lacets: %d trace(s) gardes a 8 directions, bande trop grande", jobs.count(None))
    with ThreadPoolExecutor(max(len(jobs), 1)) as ex:      # le moteur relache le verrou python
        done = [job and ex.submit(job) for job in jobs]
        out = [d.result() if d else lane[3] for d, lane in zip(done, lanes)]
    logger.info("lacets: %d cellules, %.1fs", TURN_MAX_CELLS - left, time.time() - t0)
    return out


def cells(path):
    """Cellules sous un trace, lisse ou non."""
    return np.rint(path).astype(int)


def _box(q, half):
    """Moyenne glissante de demi-largeur half[i] ; 0 garde le point."""
    total = np.vstack([np.zeros((1, 2)), np.cumsum(q, axis=0)])
    i = np.arange(len(q))
    return (total[i + half + 1] - total[i - half]) / (2 * half + 1)[:, None]


def smooth(path, is_open, resolution):
    """Trace lisse sur SMOOTH_M, en indices de cellule fractionnaires. Il ne quitte pas les cellules ouvertes :
    la ou il le ferait, le trace d'origine reste."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    if d[-1] < 2:
        return path.astype(float)
    t = np.linspace(0, d[-1], int(np.ceil(d[-1])) + 1)
    q = np.c_[np.interp(t, d, path[:, 0]), np.interp(t, d, path[:, 1])]
    i, wide = np.arange(len(q)), max(int(SMOOTH_M / resolution / 2), 1)
    half = np.minimum(np.minimum(i, i[::-1]), wide)
    while True:
        out = _box(q, half)
        bad = np.zeros(len(q), bool)
        for f in (0, 0.25, 0.5, 0.75):
            hit = ~is_open[tuple(cells(out[:-1] + f * np.diff(out, axis=0)).T)]
            bad[:-1] |= hit
            bad[1:] |= hit
        bad &= half > 0
        if not bad.any():
            return out
        # fenetre fermee la, et rouverte peu a peu autour
        half = np.minimum(half, distance_transform_edt(~bad).astype(int))
