# plus court chemin sur la grille, et variantes par penalite du couloir deja pris

import logging
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

from alpineroute.config import PENALTY_MULTIPLIER, PENALTY_BUFFER_PX, PENALTY_BUFFER_M
from alpineroute.routing.engine import shortest_path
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
