# jonctions : relier un point hors sentier au reseau en marchant, au lieu de sauter au sentier le plus proche
# duree a pied vers chaque accroche + duree reseau entre accroches, la meilleure somme gagne

import logging
from dataclasses import dataclass

import numpy as np

from alpineroute.config import (
    JUNCTION_CANDIDATES, JUNCTION_RADIUS_M, JUNCTION_REPLAYS,
)
from alpineroute.routing.engine import flood, path_to
from alpineroute.routing.network import valhalla_locate, valhalla_matrix
from alpineroute.utils import PointOutOfBoundsError, wgs84_to_pixel

logger = logging.getLogger(__name__)


@dataclass
class Reach:
    """Tout ce qu'on atteint a pied autour d'un point (ou d'ou on l'atteint, si backward)."""
    point: tuple            # (lat, lon)
    grid: object            # RasterPass autour du point
    seconds: np.ndarray
    came: np.ndarray
    backward: bool

    def cell(self, latlon):
        """Cellule d'un point, None si hors de la grille ou inaccessible."""
        try:
            rc = wgs84_to_pixel(latlon[0], latlon[1], self.grid.terrain.transform, self.seconds.shape)[:2]
        except PointOutOfBoundsError:
            return None
        return rc if np.isfinite(self.seconds[rc]) else None

    def path(self, latlon):
        """Cellules entre le point et latlon, dans le sens de la marche."""
        return path_to(self.came, self.cell(latlon), self.backward)


def reach(point, grid, backward=False):
    seconds, came = flood(grid.terrain.dem, grid.cost, grid.start_rc, grid.resolution, backward)
    return Reach(point, grid, seconds, came, backward)


def hooks(r, max_difficulty, k=JUNCTION_CANDIDATES):
    """Accroches du reseau accessibles a pied, les k moins cheres. -> [((lat, lon), secondes)]"""
    found = valhalla_locate(r.point, max_difficulty=max_difficulty, radius_m=JUNCTION_RADIUS_M)
    out = {}
    for e in (found[0].get("edges") if found else None) or []:
        p = (e["correlated_lat"], e["correlated_lon"])
        rc = r.cell(p)
        if rc is not None:
            out[round(p[0], 5), round(p[1], 5)] = (p, float(r.seconds[rc]))
    return sorted(out.values(), key=lambda h: h[1])[:k]


def best_pairs(a, b, max_difficulty, n=JUNCTION_REPLAYS):
    """Paires d'accroches (depart, arrivee) par duree totale croissante, n au plus.
    Le tri vient de la matrice Valhalla, trop lente au-dela de T4 : a departager ensuite avec nos vitesses."""
    starts, ends = hooks(a, max_difficulty), hooks(b, max_difficulty)
    if not starts or not ends:
        logger.info("jonction: %d / %d accroches accessibles", len(starts), len(ends))
        return []
    net = valhalla_matrix([p for p, _ in starts], [p for p, _ in ends], max_difficulty)
    if net is None:
        return []
    total = np.array([s for _, s in starts])[:, None] + net + np.array([s for _, s in ends])[None]
    order = [np.unravel_index(i, total.shape) for i in np.argsort(total, axis=None)[:n]]
    return [(starts[i][0], ends[j][0]) for i, j in order if np.isfinite(total[i, j])]
