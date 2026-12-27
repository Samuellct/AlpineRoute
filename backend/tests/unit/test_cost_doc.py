# le controle de la doc du cout voit bien les ecarts
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import check_cost_doc as ccd  # noqa: E402


@pytest.mark.parametrize("row, wrong", [
    ("| `STEEP_DEG` | 45 | deg |", 0), ("| `STEEP_DEG` | 46 | deg |", 1), ("| `STEEP_DEG` | beaucoup | deg |", 1),
    ("| `FLAT_SPEED_KMH` | 4,85 | km/h |", 0), ("| `FLAT_SPEED_KMH` | 4,86 | km/h |", 1),
    ("| `FLAT_SPEED_KMH` | 5 | km/h |", 1),
    ("| `TRAIL_COST_RANGE` | 0,5 ; 0,95 | - |", 0), ("| `TRAIL_COST_RANGE` | 0,5 | - |", 1),
    ("| `TRAIL_SPEED.trail_t3` | 0,87 | - |", 0), ("| `SLOPE_LIMIT_DEG.4` | 40 | - |", 0),
    ("| `TRAIL_SPEED.trail_t9` | 0,87 | - |", 1), ("texte avec `OLD_CONSTANT_M` dedans", 1),
])
def test_row(row, wrong):
    assert len(ccd.check(row)[0]) == wrong


def test_current_doc():
    with open(ccd.DOC, encoding="utf-8") as f:
        errors, n = ccd.check(f.read())
    assert errors == [] and n > 40
