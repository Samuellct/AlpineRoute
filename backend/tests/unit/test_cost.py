# surface de cout : secondes par metre a plat, preferences bornees
from unittest.mock import patch

import numpy as np
import pytest

from alpineroute.config import (
    FLAT_SPEED_KMH, GLACIER_AVOIDANCE, NODATA_VALUE, TRAIL_COST_MULTIPLIERS, TRAIL_COST_RANGE,
)
from alpineroute.cost.landcover import build_landcover_cost, classes_from_worldcover
from alpineroute.cost.surface import (
    FLAT_S_PER_M, build_terrain_base, compose_cost, hillslope_factor, roughness_factor,
)
from alpineroute.routing.engine import shortest_path

FLAT = np.zeros((20, 20), dtype=np.float32)


def test_flat_ground_is_walking_speed():
    base, _ = build_terrain_base(FLAT, FLAT)
    cost, _ = shortest_path(FLAT, compose_cost(base, FLAT, FLAT > 0), (10, 0), (10, 19), 10.0)
    assert cost == pytest.approx(190 / (FLAT_SPEED_KMH / 3.6), rel=2e-3)    # des secondes, departage compris


def test_roughness_slows_down():
    f = roughness_factor(np.array([0.0, 0.1, 0.5], np.float32))
    assert f[0] == 1.0
    assert f[2] - 1 == pytest.approx(5 * (f[1] - 1), rel=1e-4)


def test_hillslope_stays_mild():
    # l'ancien empilement montait a 150 fois le plat sur un versant a 40 deg
    f = hillslope_factor(np.array([0.0, 20.0, 40.0], np.float32))
    assert f[0] == 1.0 and 1 < f[1] < f[2] < 1.5
    assert hillslope_factor(np.float32(40), on_trail=True) < f[2]


def test_nodata_is_a_wall():
    slope = FLAT.copy()
    slope[5, 5], slope[6, 6] = NODATA_VALUE, np.nan
    base, nodata = build_terrain_base(slope, np.where(slope < 0, NODATA_VALUE, 0))
    cost = compose_cost(base, slope, nodata)
    assert np.isinf(cost[5, 5]) and np.isinf(cost[6, 6]) and np.isfinite(cost).sum() == 398


def test_glacier_avoidance_is_bounded(glacier_mask):
    lc = np.full((20, 20), 1.6, np.float32)
    for deg in (0, 15, 40):
        base, _ = build_terrain_base(FLAT + deg, FLAT, glacier_mask, lc)
        plain, _ = build_terrain_base(FLAT + deg, FLAT)
        ratio = base / plain
        assert np.allclose(ratio[glacier_mask], GLACIER_AVOIDANCE)      # quelle que soit la pente
        assert np.allclose(ratio[~glacier_mask], 1.6)


def test_known_trail_ignores_ground(glacier_mask):
    trail = np.ones((20, 20), np.float32)
    trail[:, 3] = 0.85
    base, nodata = build_terrain_base(FLAT, FLAT + 0.5, glacier_mask, np.full((20, 20), 2.0, np.float32))
    cost = compose_cost(base, FLAT, nodata, trail)
    assert np.allclose(cost[:, 3], 0.85 * FLAT_S_PER_M)
    assert np.array_equal(cost[:, 4:], base[:, 4:])     # pas de penalite a cote du sentier


def test_trail_factors_in_range():
    lo, hi = TRAIL_COST_RANGE
    assert all(lo <= v <= hi for v in TRAIL_COST_MULTIPLIERS.values())
    t = TRAIL_COST_MULTIPLIERS
    assert t["trail_t1t2"] <= t["trail_t3"] <= t["trail_t4"] <= t["trail_t5"] <= t["trail_t6"]


# ---- repli WorldCover : eau et bati ne font plus mur ----

def test_worldcover_never_blocks():
    codes = np.array([[10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100, 0, 7]], dtype=np.uint8)
    cost = build_landcover_cost(classes_from_worldcover(codes))
    assert cost.min() >= 1.0 and cost.max() <= 2.0
    assert cost[0, 2] == 1.0 and cost[0, 11] == 1.0 and cost[0, 12] == 1.0


def test_t4_trail_still_beats_open_ground():
    # plus lent, mais jamais au point de perdre son avantage
    assert TRAIL_COST_MULTIPLIERS["trail_t6"] == TRAIL_COST_RANGE[1] < 1.0


def test_glacier_stays_avoided_under_a_recorded_segment():
    slope, nodata = np.zeros((3, 3), np.float32), np.zeros((3, 3), bool)
    glacier = np.zeros((3, 3), bool)
    glacier[1] = True
    base, _ = build_terrain_base(slope, np.zeros((3, 3), np.float32), glacier)
    segment = np.full((3, 3), 0.6, np.float32)
    cost = compose_cost(base, slope, nodata, segment, glacier)
    assert cost[1, 1] == pytest.approx(GLACIER_AVOIDANCE * 0.6 * FLAT_S_PER_M)
    assert cost[0, 0] == pytest.approx(0.6 * FLAT_S_PER_M)


@pytest.mark.parametrize("lat, lon, name", [
    (45.9, 6.9, "N45E006"), (45.75, 7.05, "N45E006"), (46.2, 6.9, "N45E006"), (44.9, 6.9, "N42E006"),
    (45.5, 5.9, "N45E003"), (45.0, 9.0, "N45E009"), (-0.5, -0.5, "S03W003")])
def test_worldcover_tiles_are_3_degrees_wide(lat, lon, name):
    from alpineroute.cost.landcover import get_worldcover_tile_name
    assert get_worldcover_tile_name(lat, lon) == name


def test_worldcover_reads_every_tile_of_the_area(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from alpineroute.cost import landcover as lc
    box = {"lon_min": 5.9, "lon_max": 6.1, "lat_min": 44.9, "lat_max": 45.1}
    assert lc.worldcover_tiles(box) == ["N42E003", "N42E006", "N45E003", "N45E006"]
    assert lc.worldcover_tiles({**box, "lon_max": 6.0, "lat_max": 45.0}) == ["N42E003"]
    for i, name in enumerate(lc.worldcover_tiles(box), 1):
        lat, lon = int(name[1:3]), int(name[4:])
        with rasterio.open(tmp_path / f"{name}.tif", "w", driver="GTiff", width=300, height=300, count=1, dtype="uint8",
                           crs="EPSG:4326", transform=from_origin(lon, lat + 3, 0.01, 0.01)) as ds:
            ds.write(np.full((300, 300), 10 * i, np.uint8), 1)
    real = rasterio.open
    with patch.object(lc.rasterio, "open", lambda p, *a: real(tmp_path / (p.split("_10m_2021_v200_")[1][:7] + ".tif"))):
        data, tr, _ = lc.load_worldcover_windowed(box)
    assert data.shape == (20, 20)
    assert [data[-1, 0], data[-1, -1], data[0, 0], data[0, -1]] == [10, 20, 30, 40]


def test_neutral_glacier_costs_like_the_rest():
    ice = np.zeros((20, 20), bool)
    ice[5:10] = True
    base, nodata = build_terrain_base(FLAT, FLAT, ice)
    plain, _ = build_terrain_base(FLAT, FLAT)
    assert np.allclose(compose_cost(base, FLAT, nodata, neutral=ice), plain)
    assert np.allclose(compose_cost(base, FLAT, nodata)[ice], plain[ice] * GLACIER_AVOIDANCE)
