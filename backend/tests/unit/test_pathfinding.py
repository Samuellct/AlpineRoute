# moteur compile et variantes ; scipy sur graphe explicite sert d'arbitre sur de petites grilles
import math

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from alpineroute.routing import engine
from alpineroute.routing.pathfinding import (
    _apply_penalty, corridor, run_alternatives, run_pathfinding,
)
from alpineroute.utils import RouteNotFoundError


def _oracle(dem, mult, s, e, res, k):
    """Plus court chemin par un graphe explicite, cout seulement."""
    H, W = dem.shape
    src, dst, w = [], [], []
    for r in range(H):
        for c in range(W):
            for dr, dc in engine.neighborhood(k):
                r2, c2 = r + dr, c + dc
                if not (0 <= r2 < H and 0 <= c2 < W):
                    continue
                m = engine._mean_mult(mult, r, c, dr, dc)
                if np.isfinite(m):
                    d = res * math.hypot(dr, dc)
                    src.append(r * W + c)
                    dst.append(r2 * W + c2)
                    w.append(d * m * engine.pace((dem[r2, c2] - dem[r, c]) / d))
    g = csr_matrix((w, (src, dst)), shape=(H * W, H * W))
    return dijkstra(g, indices=s[0] * W + s[1])[e[0] * W + e[1]]


@pytest.mark.parametrize("k", [8, 16])
def test_same_cost_as_explicit_graph(k):
    rng = np.random.default_rng(k)
    for _ in range(5):
        dem = np.cumsum(rng.normal(0, 1.5, (25, 32)), axis=0).astype(np.float32)
        mult = rng.uniform(0.5, 4, dem.shape).astype(np.float32)
        mult[rng.random(dem.shape) < 0.15] = np.inf
        s, e = (0, 0), (24, 31)
        mult[s] = mult[e] = 1.0
        cost, path = engine.shortest_path(dem, mult, s, e, 2.0, connectivity=k)
        want = _oracle(dem, mult, s, e, 2.0, k)
        assert cost == pytest.approx(want, rel=1e-5) or (np.isinf(cost) and np.isinf(want))
        if len(path):
            assert tuple(path[0]) == s and tuple(path[-1]) == e
            assert np.isfinite(mult[path[:, 0], path[:, 1]]).all()


def test_min_pace_is_a_lower_bound():
    # sinon A* rate le meilleur chemin
    assert min(engine.pace(g) for g in np.linspace(-3, 3, 6001)) >= engine.MIN_PACE * 0.999


def test_climbing_costs_more_than_going_down():
    dem = np.tile(np.arange(30, dtype=np.float32) * 0.6, (30, 1))
    one = np.ones_like(dem)
    up, _ = engine.shortest_path(dem, one, (15, 0), (15, 29), 2.0)
    down, _ = engine.shortest_path(dem, one, (15, 29), (15, 0), 2.0)
    assert up > down


def test_knight_move_does_not_jump_a_wall():
    mult = np.ones((9, 9), np.float32)
    mult[4, :] = np.inf
    assert len(engine.shortest_path(np.zeros((9, 9)), mult, (0, 4), (8, 4), 1.0, connectivity=16)[1]) == 0


def test_out_of_grid_is_refused():
    # le noyau compile lirait n'importe quelle memoire
    with pytest.raises(ValueError):
        engine.shortest_path(np.zeros((5, 5)), np.ones((5, 5)), (0, 0), (5, 0), 1.0)


def test_wall_forces_detour():
    mult = np.ones((20, 20), np.float32)
    mult[1:, 10] = np.inf
    path, cost, _ = run_pathfinding(np.zeros((20, 20)), mult, (10, 0), (10, 19), 1.0)
    assert cost > 0 and all(r == 0 for r, c in path if c == 10)


def test_wall_between_points_is_no_route():
    mult = np.ones((20, 20), np.float32)
    mult[:, 10] = np.inf
    with pytest.raises(RouteNotFoundError):
        run_pathfinding(np.zeros((20, 20)), mult, (0, 0), (19, 19), 1.0)


def test_alternatives_differ_and_cost_more():
    res = run_alternatives(np.zeros((80, 80)), np.ones((80, 80), np.float32), (40, 2), (40, 77), 2.0, n_alt=2)
    assert len(res) == 3
    assert res[1][1] >= res[0][1]
    assert not np.array_equal(res[0][0], res[1][0])


def test_corridor_is_a_disk_around_the_path():
    rng = np.random.default_rng(4)
    rr, cc = np.mgrid[:80, :120]
    for buf in (1, 15, 25):
        # marche au hasard qui longe les bords
        path = np.clip(np.cumsum(rng.integers(-1, 2, (300, 2)), axis=0), 0, [79, 119])
        want = np.zeros((80, 120), bool)
        for r, c in np.unique(path, axis=0):
            want |= (rr - r) ** 2 + (cc - c) ** 2 <= buf ** 2
        got = np.zeros_like(want)
        win, near = corridor(path, want.shape, buf)
        got[win] = near
        assert np.array_equal(got, want)


def test_penalty_leaves_walls_and_far_pixels():
    cost = np.ones((60, 60))
    cost[30, 31] = np.inf
    _apply_penalty(cost, np.array([[30, 30], [30, 32]]), 1.0, multiplier=5.0, buffer_px=3)
    assert np.isinf(cost[30, 31])
    assert cost[30, 30] == 5.0 and cost[0, 0] == 1.0
