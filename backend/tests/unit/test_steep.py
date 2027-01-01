# pentes fermees par le profil, passages raides releves sur le trace
import numpy as np
import pytest
from pydantic import ValidationError

from alpineroute.api.models import HikerProfile
from alpineroute.config import CLIMB_HEIGHT_M, ENDPOINT_CLEAR_M
from alpineroute.cost.steep import above_bar, slope_limits, steep_passages, steep_walls as _walls

HIKE_T3 = HikerProfile(max_grade=3)
HIKE_T6 = HikerProfile(max_grade=6)
CLIMB = HikerProfile(max_grade=6, climbing=True)
ALPINE = HikerProfile(max_grade=6, climbing=True, glacier=True, activity="alpinism")


def steep_walls(slope, profile, res, *more):
    """Relief qui a bien cette pente, du nord au sud."""
    s = np.where(slope > 0, slope, 20)
    return _walls(slope, (-np.cumsum(np.tan(np.radians(s)), axis=0) * res).astype(np.float32), profile, res, *more)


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
@pytest.mark.parametrize("profile,deg", [(CLIMB, 50), (ALPINE, 56), (ALPINE, 65), (ALPINE, 74)])
def test_step_is_a_height_whatever_the_slope(profile, deg, res):
    px = CLIMB_HEIGHT_M / np.tan(np.radians(deg)) / res
    assert not steep_walls(_band(deg, int(px - 1)), profile, res).any()
    high = _band(deg, int(px + 2))
    assert (steep_walls(high, profile, res) == (high > 0)).all()      # fermee en entier, bords compris


def test_a_ledge_does_not_split_a_bar():
    s = _band(65, 20)
    s[100:102] = 30
    s[102:122] = 65         # deux fois 43 m, 2 m de vire entre les deux
    assert steep_walls(s, ALPINE, 1.0)[80:122].all()
    s[100:112] = 30         # 12 m de replat : deux ressauts
    s[112:132], s[132:] = 65, 0
    assert not steep_walls(s, ALPINE, 1.0).any()


def test_above_a_bar():
    s = _band(65, 20)
    z = (-np.cumsum(np.tan(np.radians(np.where(s > 0, s, 20))), axis=0)).astype(np.float32)
    near = above_bar(z, s, np.ones_like(s, bool), 1.0, 50)[:, 100]
    assert near[35:100].all() and not near[:28].any() and not near[101:].any()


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


def _asked(profile, **more):
    return HikerProfile(**{**profile.model_dump(), **more})


def test_asked_slope_and_step_replace_the_defaults():
    assert slope_limits(_asked(HIKE_T3, max_slope_deg=25)) == (25, 25)
    assert slope_limits(_asked(ALPINE, max_slope_deg=45)) == (45, 75)
    assert slope_limits(_asked(ALPINE, max_slope_deg=45, max_step_m=0)) == (45, 45)
    px = int(40 / np.tan(np.radians(65)))      # ressaut de 40 m
    assert not steep_walls(_band(65, px), ALPINE, 1.0).any()
    assert steep_walls(_band(65, px), _asked(ALPINE, max_step_m=30), 1.0)[85, 100]


@pytest.mark.parametrize("profile, more", [
    (HIKE_T3, {"max_slope_deg": 50}), (ALPINE, {"max_slope_deg": 25}), (ALPINE, {"max_slope_deg": 80}), (ALPINE, {"max_step_m": 90}),
    (ALPINE, {"pace": 3}), (HIKE_T3, {"avoid_glacier": False}), (ALPINE, {"glacier": False, "avoid_glacier": False})])
def test_settings_out_of_bounds_are_refused(profile, more):
    with pytest.raises(ValidationError):
        _asked(profile, **more)


def test_old_client_profile_is_hiking():
    assert slope_limits(HikerProfile()) == (30, 30)


def test_passages_typed_and_measured():
    s = np.zeros((1, 200), np.float32)
    z = np.zeros((1, 200), np.float32)
    z[0, 30:] = np.minimum(np.arange(170) * 2, 12)
    s[0, 20:50] = 50
    s[0, 30:35] = 62
    s[0, 53:60] = 48        # 3 m de repit : meme passage
    s[0, 100:102] = 47      # un bloc
    s[0, 150:170] = 46
    trail = np.zeros_like(s, bool)
    trail[0, 140:] = True
    path = np.c_[np.zeros(200, int), np.arange(200)]
    a, b = steep_passages(path, s, z, 45, 1.0, trail)
    assert (a["length_m"], a["max_deg"], a["on_trail"]) == (40, 62, False)
    assert a["very_steep"] == [[0.03, 0.035]]
    assert a["heights_m"] == [10]
    assert (b["length_m"], b["on_trail"], b["very_steep"]) == (20, True, [])
