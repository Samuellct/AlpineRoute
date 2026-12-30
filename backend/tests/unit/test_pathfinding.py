# moteur compile et variantes ; scipy sur graphe explicite sert d'arbitre sur de petites grilles
import math

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from alpineroute.routing import engine
from alpineroute.routing.pathfinding import (
    _apply_penalty, cells, corridor, run_alternatives, run_pathfinding, smooth, with_turns,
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
                    w.append(d * (m * engine.pace((dem[r2, c2] - dem[r, c]) / d) + engine.TIE_S_PER_M))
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


# --- lacets et lissage ---

def _slope(deg, n=151, res=2.0):
    down = np.arange(n)[::-1][:, None] * np.ones((1, n)) * res * np.tan(np.radians(deg))
    return down.astype(np.float32), np.full((n, n), float(deg), np.float32)


def _legs(path, res):
    """Largeur de chaque aller en travers de la pente."""
    x = path[:, 1] * res
    s = np.sign(np.diff(x))
    i = np.flatnonzero(s)
    if not len(i):
        return np.array([])
    turns = i[np.flatnonzero(np.diff(s[i])) + 1]
    return np.abs(np.diff(np.r_[x[0], x[turns], x[-1]]))


@pytest.mark.parametrize("deg", [30, 35, 40])
def test_wide_zigzags_on_a_steep_slope(deg):
    dem, slope = _slope(deg)
    mult, up = np.ones_like(dem), ((150, 75), (0, 75))
    straight, _, _ = run_pathfinding(dem, mult, *up, 2.0)
    bent, = with_turns([(dem, slope, mult, straight, None)], 2.0)
    out = smooth(bent, np.isfinite(mult), 2.0)
    legs = _legs(out, 2.0)
    assert len(legs) >= 2 and legs.min() >= 20
    assert _legs(smooth(straight, np.isfinite(mult), 2.0), 2.0).max(initial=0) < 5     # avant : des dents de scie


def test_straight_up_when_too_steep_above_a_bar_or_told_so():
    dem, slope = _slope(43)
    mult, up = np.ones_like(dem), ((150, 75), (0, 75))
    path = run_pathfinding(dem, mult, *up, 2.0)[0]
    assert len(_legs(with_turns([(dem, slope, mult, path, None)], 2.0)[0], 2.0)) <= 1
    dem, slope = _slope(35)
    told = with_turns([(dem, slope, mult, path, np.ones_like(mult, bool))], 2.0)[0]
    assert len(_legs(told, 2.0)) <= 1
    bar = slope.copy()
    bar[100:104] = 65       # le pied d'une barre juste dessous
    out = with_turns([(dem, bar, mult, path, None)], 2.0)[0]
    above = out[(out[:, 0] < 99) & (out[:, 0] > 80)]
    assert len(_legs(above, 2.0)) <= 1 and len(_legs(out, 2.0)) >= 2      # tout droit au-dessus, des lacets ailleurs


def test_turns_skipped_when_too_big(monkeypatch):
    dem, slope = _slope(35)
    mult = np.ones_like(dem)
    path = run_pathfinding(dem, mult, (150, 75), (0, 75), 2.0)[0]
    monkeypatch.setattr("alpineroute.routing.pathfinding.TURN_MAX_CELLS", 10)
    assert with_turns([(dem, slope, mult, path, None)], 2.0)[0] is path


def test_smooth_stays_close_and_out_of_walls():
    flat = np.zeros((80, 80), np.float32)
    mult = np.ones_like(flat)
    mult[40, :60] = np.inf          # il faut faire le tour du bout du mur
    path = run_pathfinding(flat, mult, (20, 20), (60, 20), 1.0)[0]
    out = smooth(path, np.isfinite(mult), 1.0)
    assert np.isfinite(mult[tuple(cells(out).T)]).all()
    assert (out[0] == path[0]).all() and (out[-1] == path[-1]).all()
    away = np.hypot(*(out[:, None] - path[None]).transpose(2, 0, 1)).min(axis=1)
    assert away.max() < 5
    length = lambda p: np.hypot(*np.diff(p, axis=0).T).sum()
    assert length(out) < length(path)


def test_free_turns_give_the_plain_answer():
    rng = np.random.default_rng(3)
    dem = np.cumsum(rng.normal(0, 1, (40, 40)), axis=0).astype(np.float32)
    mult = rng.uniform(0.5, 3, dem.shape).astype(np.float32)
    mult[rng.random(dem.shape) < 0.15] = np.inf
    mult[0, 0] = mult[-1, -1] = 1
    want, _ = engine.shortest_path(dem, mult, (0, 0), (39, 39), 2.0, 16)
    got, path = engine.shortest_path_turns(dem, mult, (0, 0), (39, 39), 2.0, np.zeros_like(dem))
    assert got == pytest.approx(want, rel=1e-4) and tuple(path[0]) == (0, 0) and tuple(path[-1]) == (39, 39)


@pytest.mark.parametrize("deg", [32, 38])
def test_even_steep_slope_takes_the_shortest(deg):
    # au-dela de 20 deg de marche, tout droit et en biais coutent le meme temps
    dem = np.repeat(np.arange(120)[::-1, None] * 5 * math.tan(math.radians(deg)), 80, axis=1).astype(np.float32)
    path, _, _ = run_pathfinding(dem, np.ones_like(dem), (110, 40), (10, 40), 5.0)
    assert len(path) == 101 and (path[:, 1] == 40).all()
