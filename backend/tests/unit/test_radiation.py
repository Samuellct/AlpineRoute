# soleil sur un itineraire : position, horizons, ombre, tableau par demi-heure
import json
import math
import os
import sys

import numpy as np
import pytest

from alpineroute.cost import radiation as rad
from alpineroute.cost.radiation import solar_position

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import build_horizons as bh  # noqa: E402


# ---- position solaire ----

class TestSolarPosition:
    def test_summer_noon_chamonix(self):
        # 21 juin (doy 172), ~12h30 UTC -> midi solaire a Chamonix (lon ~6.9)
        elev, az = solar_position(172, 12.5, 45.92, 6.87)
        # elevation ~65-68 deg en ete au solstice
        assert 55 < elev < 75, f"elevation={elev}"
        # azimut ~180-215 (sud, legerement ouest apres midi solaire)
        assert 150 < az < 220, f"azimut={az}"

    def test_winter_noon(self):
        # 21 dec (doy 355), midi solaire
        elev, az = solar_position(355, 12.0, 45.92, 6.87)
        # elevation basse en hiver ~20-25 deg
        assert 10 < elev < 35, f"elevation={elev}"

    def test_night(self):
        # minuit en ete -> soleil sous l'horizon
        elev, _ = solar_position(172, 1.0, 45.92, 6.87)
        assert elev < 0

    def test_sunrise_positive(self):
        # 7h UTC en ete -> soleil leve
        elev, _ = solar_position(172, 7.0, 45.92, 6.87)
        assert elev > 0


# ---- horizons ----

def _horizons(z, pad, h, w):
    dist = np.array([d for d in bh.distances() if d <= pad - 2])
    return bh.horizons(z.astype(np.float32), pad, h, w, dist, bh.N_AZIMUTHS, rad.HORIZON_STEP_DEG)


def test_horizon_flat_and_wall():
    z = np.full((120, 120), 2000.0)
    assert _horizons(z, 50, 20, 20).max() == 0
    # mur de 500 m, 25 cellules au sud de la derniere ligne : 63 deg vu de la
    z[94:] = 2500
    out = _horizons(z, 50, 20, 20) * rad.HORIZON_STEP_DEG
    assert out[19, 10, 18] == pytest.approx(math.degrees(math.atan(500 / 250)), abs=0.5)
    assert out[19, 10, 0] == 0


def test_no_crest_is_skipped():
    # une crete d'une cellule, ou qu'elle soit a moins de 300 m, masque toujours le soleil
    for d in range(1, 30):
        z = np.full((80, 80), 2000.0)
        z[:, 40 + d] = 2300
        assert _horizons(z, 40, 1, 1)[0, 0, 9] > 0


def test_horizon_interpolated_between_directions():
    h = np.zeros((1, 36), np.float32)
    h[0, 9], h[0, 10] = 10, 20
    assert rad.horizon_at(h, 95.0)[0] == pytest.approx(15)
    h[0, 35], h[0, 0] = 8, 4
    assert rad.horizon_at(h, 355.0)[0] == pytest.approx(6)


# ---- tableau de la journee ----

def test_north_and_south_faces():
    slope, aspect = np.array([45.0, 45.0]), np.array([0.0, 180.0])
    t = rad.sun_table(12, 45.9, 6.9, slope, aspect, np.zeros((2, 36), np.float32))
    assert t.shape == (2, 48)
    assert t[0].max() == 0            # face nord en decembre : jamais
    assert t[1, 26] > 0.8             # face sud a 13 h : presque de face
    assert t[1, 4] == 0               # nuit


def test_east_face_in_the_morning_and_shadow():
    slope, aspect = np.array([40.0, 40.0]), np.array([90.0, 90.0])
    horizons = np.zeros((2, 36), np.float32)
    horizons[1] = 80                  # au fond d'un trou
    t = rad.sun_table(7, 45.9, 6.9, slope, aspect, horizons)
    assert t[0, 18] > t[0, 34]        # 9 h contre 17 h
    assert t[1].max() == 0


@pytest.mark.parametrize("month, rise, down", [(6, 5.7, 21.4), (12, 8.1, 16.8)])
def test_daylight_chamonix(month, rise, down):
    # ephemeride de Chamonix le 15 : 5 h 42 et 21 h 28, 8 h 08 et 16 h 48, a quelques minutes
    up, end = rad.daylight(month, 45.92, 6.87)
    assert up == pytest.approx(rise, abs=0.15) and end == pytest.approx(down, abs=0.15)


# ---- lecture de l'edition ----

def test_read_horizons(edition_dir):
    import rasterio
    from rasterio.transform import from_origin
    assert rad.read_horizons(np.array([[5.0, 5.0]])) is None
    (edition_dir / "v1" / "horizon").mkdir(parents=True)
    arr = np.arange(36 * 200 * 200, dtype=np.uint32).reshape(36, 200, 200).astype(np.uint8)
    with rasterio.open(edition_dir / "v1" / rad.HORIZON_FILE, "w", driver="GTiff", width=200, height=200, count=36,
                       dtype="uint8", tiled=True, blockxsize=128, blockysize=128,
                       transform=from_origin(0, 2000, 10, 10), crs="EPSG:2154") as ds:
        ds.write(arr)
    (edition_dir / "v1" / "manifest.json").write_text(json.dumps(
        {"horizon": {"bbox_l93": [0, 0, 2000, 2000], "resolution_m": 10, "azimuths": 36, "step_deg": 0.5}}))
    (edition_dir / "current.txt").write_text("v1")
    xy = np.array([[5.0, 1995.0], [1500.0, 3.0], [1284.9, 700.1], [0.0, 2000.0]])
    want = [arr[:, 0, 0], arr[:, 199, 150], arr[:, 129, 128], arr[:, 0, 0]]
    assert np.array_equal(rad.read_horizons(xy), np.array(want) * 0.5)
    assert rad.read_horizons(np.array([[5.0, 1995.0], [2500.0, 5.0]])) is None
