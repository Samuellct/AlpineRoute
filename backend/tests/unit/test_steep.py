# pentes fermees par le profil, passages raides releves sur le trace
import numpy as np
import pytest

from alpineroute.api.models import HikerProfile
from alpineroute.config import CLIMB_STEP_M, ENDPOINT_CLEAR_M
from alpineroute.cost.steep import slope_limits, steep_passages, steep_walls

HIKE_T3 = HikerProfile(max_grade=3)
HIKE_T6 = HikerProfile(max_grade=6)
CLIMB = HikerProfile(max_grade=6, climbing=True)
ALPINE = HikerProfile(max_grade=6, climbing=True, glacier=True, activity="alpinism")


def _band(deg, width, n=200):
    s = np.zeros((n, n), np.float32)
    s[80:80 + width] = deg
    return s


@pytest.mark.parametrize("deg,profile,closed", [
    (28, HIKE_T3, False), (32, HIKE_T3, True),
    (44, HIKE_T6, False), (47, HIKE_T6, True),
    (47, CLIMB, False), (62, CLIMB, True),
    (54, ALPINE, False), (62, ALPINE, False), (77, ALPINE, True),
])
def test_short_step_by_profile(deg, profile, closed):
    assert steep_walls(_band(deg, 10), profile, 1.0)[85, 100] == closed


@pytest.mark.parametrize("res", [1.0, 2.0])
@pytest.mark.parametrize("profile,deg", [(CLIMB, 50), (ALPINE, 60)])
def test_step_length_rule(profile, deg, res):
    px = int(CLIMB_STEP_M / res)
    ok = steep_walls(_band(deg, px), profile, res)
    assert not ok.any()
    assert steep_walls(_band(deg, px + 6), profile, res).any(axis=0).all()     # le mur barre toute la largeur


def test_alpinism_opens_long_steep_snow():
    s = _band(50, 120)
    assert steep_walls(s, CLIMB, 1.0).any() and not steep_walls(s, ALPINE, 1.0).any()


def test_trail_and_endpoints_stay_open():
    s = np.full((200, 200), 80.0, np.float32)
    trail = np.zeros((200, 200), bool)
    trail[:, 7] = True
    walls = steep_walls(s, HIKE_T3, 1.0, trail, [(100, 100), (0, 199)])
    assert not walls[:, 7].any()
    assert not walls[100, 100 + ENDPOINT_CLEAR_M] and walls[100, 101 + ENDPOINT_CLEAR_M]
    assert not walls[0, 199] and walls[199, 199]


def test_old_client_profile_is_hiking():
    assert slope_limits(HikerProfile()) == (40, 40)


def test_passages_typed_and_measured():
    s = np.zeros((1, 200), np.float32)
    s[0, 20:50] = 50
    s[0, 30:35] = 62
    s[0, 53:60] = 48        # 3 m de repit : meme passage
    s[0, 100:102] = 47      # un bloc
    s[0, 150:170] = 46
    trail = np.zeros_like(s, bool)
    trail[0, 140:] = True
    path = np.c_[np.zeros(200, int), np.arange(200)]
    a, b = steep_passages(path, s, 45, 1.0, trail)
    assert (a["length_m"], a["max_deg"], a["on_trail"]) == (40, 62, False)
    assert a["very_steep"] == [[0.03, 0.035]]
    assert (b["length_m"], b["on_trail"], b["very_steep"]) == (20, True, [])
