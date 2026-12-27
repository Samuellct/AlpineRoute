#!/usr/bin/env python3
"""
Benchmark performance sur grilles synthetiques.
Pas un test pytest -- script standalone.

Usage:
    cd backend
    python scripts/bench_load.py
    python scripts/bench_load.py --json
"""
import json
import sys
import time
import tracemalloc
import numpy as np

# hack path pour import depuis backend/
sys.path.insert(0, ".")

from alpineroute.dem.terrain import compute_slope_aspect, compute_roughness
from alpineroute.cost.surface import build_base_cost
from alpineroute.routing.engine import warm_up
from alpineroute.routing.pathfinding import run_pathfinding


def make_synthetic_dem(size, seed=42):
    """Genere un DEM realiste: plan incline + bruit perlin-like."""
    rng = np.random.default_rng(seed)
    rows, cols = size, size
    # gradient global 2500-3500m
    base = np.linspace(2500, 3500, rows).reshape(-1, 1)
    dem = np.broadcast_to(base, (rows, cols)).copy().astype(np.float32)
    # bruit a differentes echelles
    dem += rng.normal(0, 20, dem.shape).astype(np.float32)
    return dem


def make_chamonix_dem(size, seed=123):
    """DEM avec pentes variees: fond de vallee + versants + arete."""
    rng = np.random.default_rng(seed)
    rows, cols = size, size
    # forme en V: vallee au centre, pentes de chaque cote
    x = np.linspace(-1, 1, cols)
    profile = 2500 + 500 * np.abs(x)  # vallee a 2500, cretes a 3000
    dem = np.broadcast_to(profile, (rows, cols)).copy().astype(np.float32)
    # gradient N-S aussi
    ns = np.linspace(0, 300, rows).reshape(-1, 1)
    dem += ns
    # bruit
    dem += rng.normal(0, 15, dem.shape).astype(np.float32)
    return dem


def bench_terrain(dem, resolution=1.0):
    t0 = time.time()
    slope, aspect = compute_slope_aspect(dem, resolution)
    dt_slope = time.time() - t0

    t0 = time.time()
    roughness = compute_roughness(dem, resolution)
    dt_rough = time.time() - t0

    return slope, aspect, roughness, dt_slope + dt_rough


def bench_cost(dem, slope, aspect, roughness):
    t0 = time.time()
    cost, _ = build_base_cost(dem, slope, aspect, roughness, glacier_mask=None)
    return cost, time.time() - t0


def bench_pathfinding(dem, cost, resolution=1.0):
    n = cost.shape[0]
    path, _, dt = run_pathfinding(dem, cost, (1, 1), (n - 2, n - 2), resolution)
    return len(path), dt


def run_bench(size, dem_func=make_synthetic_dem):
    tracemalloc.start()
    dem = dem_func(size)
    slope, aspect, roughness, dt_terrain = bench_terrain(dem)
    cost, dt_cost = bench_cost(dem, slope, aspect, roughness)
    n_pts, dt_path = bench_pathfinding(dem, cost)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "scenario": dem_func.__name__,
        "size": size,
        "terrain_s": round(dt_terrain, 2),
        "cost_s": round(dt_cost, 2),
        "path_s": round(dt_path, 2),
        "path_pts": n_pts,
        "peak_mb": round(peak / 1024 / 1024, 1),    # sans le tas du moteur compile
    }


if __name__ == "__main__":
    warm_up()
    runs = [(s, make_synthetic_dem) for s in (1000, 3000, 5000)] + [(s, make_chamonix_dem) for s in (1000, 3000)]
    results = [run_bench(s, f) for s, f in runs]
    if "--json" in sys.argv:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print("  ".join(f"{k}={v}" for k, v in r.items()))
