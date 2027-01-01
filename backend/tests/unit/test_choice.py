# arbitre : ordre des candidats, marge, difficulte, hors sentier
import itertools

import pytest

from alpineroute.routing import choice
from alpineroute.routing.choice import Candidate, choose, difficulty, on_paths


def _c(kind, hours, km=None, barred=False, lon=6.0):
    return Candidate(kind, [[lon, 45.0, 0], [lon, 45.1, 0]], hours, difficulty(km or {}), barred)


NEVER, ALWAYS = (lambda c: False), (lambda c: True)


@pytest.mark.parametrize("activity", ["hiking", "alpinism"])
def test_order_of_candidates_never_matters(activity):
    pool = [_c("network", 3.0, {1: 5}, lon=6.1), _c("network", 2.75, {2: 5}, lon=6.2), _c("network", 2.6, {3: 4}, lon=6.3),
            _c("gpx", 2.75, {choice.ALPINE: 3}, lon=6.4), _c("offtrail", 1.9, lon=6.5), _c("network", 1.0, {1: 1}, barred=True)]
    first = {id(choose(list(p), activity, NEVER)) for p in itertools.permutations(pool)}
    assert len(first) == 1


def test_equal_candidates_still_give_one_answer():
    a, b = _c("network", 2.0, {2: 3}, lon=6.1), _c("network", 2.0, {2: 3}, lon=6.2)
    assert on_paths([a, b]) is on_paths([b, a])


@pytest.mark.parametrize("fast, easy_stays", [(1.82, True), (1.79, False)])
def test_easier_stays_unless_ten_percent_are_saved(fast, easy_stays):
    easy, hard = _c("network", 2.0, {1: 6}), _c("network", fast, {2: 4})
    assert (on_paths([easy, hard]) is easy) is easy_stays


def test_difficulty_reads_from_the_hardest_down():
    assert difficulty({4: 0.2, 2: 1}) > difficulty({3: 5, 2: 5}) > difficulty({3: 1, 2: 9}) > difficulty({2: 9.8}) > difficulty({2: 4}) > difficulty({1: 30})
    assert difficulty({4: 0.03, 2: 1}) == difficulty({2: 1.03})      # 30 m de T4 : meme tranche
    assert difficulty({2: 6.1}) == difficulty({2: 5.8})
    assert difficulty({choice.ALPINE: 0.2}) > difficulty({6: 9})


@pytest.mark.parametrize("activity, hours, served, off", [
    ("hiking", 1.9, NEVER, False), ("hiking", 2.1, NEVER, True),
    ("alpinism", 1.05, NEVER, False), ("alpinism", 1.2, NEVER, True), ("alpinism", 1.2, ALWAYS, False)])
def test_off_trail_has_to_be_worth_it(activity, hours, served, off):
    net, raw = _c("network", hours, {2: 3}), _c("offtrail", 1.0)
    assert (choose([net, raw], activity, served) is raw) is off


def test_off_trail_is_compared_to_the_fastest_path_not_the_easiest():
    easy, quick, raw = _c("network", 1.15, {1: 3}), _c("network", 1.08, {2: 3}), _c("offtrail", 1.0)
    assert choose([easy, quick, raw], "alpinism", NEVER) is easy


def test_barred_never_first_even_alone():
    assert choose([_c("gpx", 1.0, barred=True)], "alpinism", NEVER) is None
    assert choose([_c("gpx", 1.0, barred=True), _c("offtrail", 9.0)], "alpinism", NEVER).kind == "offtrail"


def _climb(hours, metres):
    return Candidate("offtrail", [[6.5, 45.0, 0], [6.5, 45.1, 0]], hours, climb_m=metres)


@pytest.mark.parametrize("hours, metres, off", [(1.3, 200, False), (1.9, 41, False), (2.1, 200, True), (1.3, 40, True)])
def test_a_computed_face_stays_behind_a_known_path(hours, metres, off):
    # Chamonix vers le Midi : 6,35 h par la face, 8,38 h par le Requin
    net, face = _c("network", hours, {6: 3}), _climb(1.0, metres)
    assert (choose([net, face], "alpinism", NEVER) is face) is off


def test_recorded_course_with_a_drawn_end_passes_a_face_but_nothing_else():
    course = Candidate("gpx", [[6.1, 45.0, 0], [6.1, 45.1, 0]], 1.3, barred=True, walked=True)
    drawn = Candidate("gpx", [[6.2, 45.0, 0], [6.2, 45.1, 0]], 1.1, barred=True)
    assert choose([course, drawn, _climb(1.0, 200)], "alpinism", NEVER) is course
    assert choose([course, _climb(1.0, 0)], "alpinism", NEVER).kind == "offtrail"
    assert choose([drawn, _climb(1.0, 200)], "alpinism", NEVER).kind == "offtrail"
