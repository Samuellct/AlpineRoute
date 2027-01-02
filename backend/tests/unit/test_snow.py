# lecture des sorties datees et seuils de neige en place
import json
import os

import pytest

from alpineroute.config import SNOW_LIKELY_ABOVE_M
from bench import snow, snow_bulletins


def _doc(text, high=3000, low=2000, line=None):
    return {"date_start": "2024-07-10", "activities": ["hiking"], "elevation_max": high, "elevation_min": low,
            "elevation_up_snow": line, "locales": [{"conditions": text}]}


@pytest.mark.parametrize("text, snowy, bare", [
    ("Encore des névés sous le col", [3000], []),
    ("Un peu de neige sur l'arête", [3000], []),
    ("Pas de neige, terrain sec", [], [2000, 3000]),
    ("Entièrement déneigé", [], [2000, 3000]),
    ("Risque de chutes de neige demain", None, None),
    ("Belle journée", None, None),
    ("Pas de neige sous 2500 m, neige dure au-dessus", [3000], [2000, 2400]),
])
def test_what_an_outing_says(text, snowy, bare):
    r = snow.read(_doc(text))
    if snowy is None:
        assert r is None        # rien de dit n'est pas "sans neige"
        return
    assert r["snow"] == snowy and ([r["bare"][0], r["bare"][-1]] if r["bare"] else []) == bare


def test_snow_line_splits_the_outing():
    r = snow.read(_doc("ski", line=2600))
    assert r["snow"][0] == 2600 and r["bare"][-1] == 2500


def test_bulletins_only_lower_a_month():
    rows = [(2020, 1, z) for z in (500, 700, 900, 1500)] + [(2020, 4, z) for z in (2000, 2100, 2200, 2300)]
    limits = snow_bulletins.lowered({1: 1200, 4: 1500, 7: 2800}, rows)
    assert limits == {1: 600, 4: 1500, 7: 2800}
    assert snow_bulletins.missed(limits, rows) == [1, 8]


def test_thresholds_in_place_are_the_measured_ones():
    with open(os.path.join(os.path.dirname(snow.__file__), "results", "snow.json"), encoding="utf-8") as f:
        d = json.load(f)
    with open(os.path.join(os.path.dirname(snow.__file__), "results", "snow_bulletins.json"), encoding="utf-8") as f:
        b = json.load(f)
    assert {int(k): v for k, v in b["above_m"].items()} == SNOW_LIKELY_ABOVE_M
    assert all(v <= d["above_m"][k] for k, v in b["above_m"].items())      # les bulletins ne remontent jamais un seuil
    for years in b["unseen_years"].values():
        n, total = years["after"]
        assert n / total < 0.25
    assert d["check"]["recall"] >= 0.8 and d["check_summer"]["recall"] >= 0.8
