# tests analyse terrain (pente, aspect, rugosite)
import numpy as np
import pytest

from alpineroute.config import NODATA_VALUE
from alpineroute.dem.terrain import compute_slope_aspect, compute_roughness


class TestSlopeAspect:
    def test_flat_dem_zero_slope(self, flat_dem):
        slope, aspect = compute_slope_aspect(flat_dem, resolution=1.0)
        # les bords sont dilates donc on check le centre
        center = slope[5:15, 5:15]
        valid = center != NODATA_VALUE
        assert np.all(center[valid] < 1.0)

    def test_east_facing_slope(self):
        """DEM qui monte vers l'est -> face ouest (aspect ~ 270)."""
        dem = np.zeros((30, 30), dtype=np.float32)
        for c in range(30):
            dem[:, c] = 3000.0 + c * 10.0  # monte vers l'est
        slope, aspect = compute_slope_aspect(dem, resolution=1.0)
        center_slope = slope[10:20, 10:20]
        center_aspect = aspect[10:20, 10:20]
        valid = (center_slope != NODATA_VALUE) & (center_aspect != NODATA_VALUE)
        # pente non nulle
        assert np.mean(center_slope[valid]) > 5.0
        # aspect ~ 270 (face ouest, car la pente descend vers l'ouest)
        mean_aspect = np.mean(center_aspect[valid])
        assert 240 < mean_aspect < 300

    def test_nodata_propagated(self, flat_dem):
        dem = flat_dem.copy()
        dem[10, 10] = NODATA_VALUE
        slope, aspect = compute_slope_aspect(dem, resolution=1.0)
        # le pixel nodata + ses voisins dilates
        assert slope[10, 10] == NODATA_VALUE


def _plane(gx, gy, res, n=60):
    y, x = np.mgrid[:n, :n] * res
    return (2000 + gx * x + gy * y).astype(np.float32)


def test_roughness_ignores_the_slope():
    # l'ancien ecart-type 3x3 donnait 0,8 m sur ce plan lisse a 45 deg
    for g in (0.0, 0.5, 1.0):
        r = compute_roughness(_plane(g, g / 2, 1.0), 1.0)
        assert np.abs(r[5:-5, 5:-5]).max() < 1e-3


def test_roughness_sees_blocks():
    rng = np.random.default_rng(99)
    r = compute_roughness(_plane(0.6, 0, 1.0) + rng.normal(0, 0.3, (60, 60)).astype(np.float32), 1.0)
    # 13 cellules dans le disque : moyenne de |bruit| = 0,3 x 0,8 x racine(12/13)
    assert np.median(r[5:-5, 5:-5]) == pytest.approx(0.23, abs=0.03)


def test_roughness_nodata_and_coarse_grid():
    dem = _plane(0.5, 0, 1.0)
    dem[20:30, 20:30] = NODATA_VALUE
    r = compute_roughness(dem, 1.0)
    assert np.all(r[20:30, 20:30] == NODATA_VALUE)
    assert r[dem != NODATA_VALUE].min() >= 0 and r[dem != NODATA_VALUE].max() < 0.6   # pas de faux ressaut de 2000 m
    assert np.all(compute_roughness(dem, 5.0)[dem != NODATA_VALUE] == 0)


def test_smoothing_ignores_nodata_and_calms_noise():
    from alpineroute.dem.terrain import smooth_dem
    rng = np.random.default_rng(1)
    dem = (2000 + rng.normal(0, 1, (60, 60))).astype(np.float32)
    dem[:, 30:] = -9999.0
    z = smooth_dem(dem, 1.0)
    assert np.isnan(z[:, 30:]).all()
    assert abs(np.nanmean(z) - 2000) < 0.2 and np.nanstd(z) < 0.4
    s, _ = compute_slope_aspect(dem, 1.0)
    assert np.median(s[5:-5, 5:25]) < 15   # brut : 40 deg et plus
    assert np.allclose(smooth_dem(dem, 5.0)[:, :30], dem[:, :30])   # 5 m : rien a lisser


@pytest.mark.parametrize("res", [1.0, 2.0, 5.0])
def test_bands_change_nothing(res, monkeypatch):
    from alpineroute.dem import terrain
    rng = np.random.default_rng(7)
    dem = (2000 + np.cumsum(rng.normal(0, 2, (301, 90)), axis=0)).astype(np.float32)
    dem[120:135, 20:40] = NODATA_VALUE    # trou a cheval sur une couture
    dem[250, 5] = np.nan
    monkeypatch.setattr(terrain, "BAND_ROWS", 10_000)
    whole = [*compute_slope_aspect(dem, res), compute_roughness(dem, res)]
    monkeypatch.setattr(terrain, "BAND_ROWS", 64)
    bands = [*compute_slope_aspect(dem, res), compute_roughness(dem, res)]
    assert all(b.dtype == np.float32 for b in bands)
    assert np.abs(whole[0] - bands[0]).max() < 1e-9    # bruit d'arrondi la ou la pente est nulle
    sloped = whole[0] > 1e-6
    assert np.array_equal(whole[1][sloped], bands[1][sloped])
    assert np.array_equal(whole[2], bands[2])
