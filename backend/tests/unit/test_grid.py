# choix des mailles et de la marge sous budget memoire
import math

import numpy as np
import pytest

from alpineroute.stages import path as path_stage
from alpineroute.config import CALC_MAX_MB
from alpineroute.dem import grid
from alpineroute.utils import GridTooLargeError, compute_bbox, l93_to_wgs84


def _pick(dx_km, dy_km, res=None):
    x, y = 1_000_300, 6_540_700      # expres pas alignes sur le km
    a = l93_to_wgs84(x, y)[::-1]
    b = l93_to_wgs84(x + dx_km * 1000, y + dy_km * 1000)[::-1]
    return grid.fit_grid(lambda m, r: compute_bbox(a, b, margin_m=m), res)


def test_default_never_over_budget():
    seen, refused = set(), []
    for dist in (0.2, 1, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30):
        for deg in range(0, 180, 15):
            dx, dy = dist * math.cos(math.radians(deg)), dist * math.sin(math.radians(deg))
            try:
                bboxes, res = _pick(dx, dy)
            except GridTooLargeError:
                refused.append(dist)
                continue
            seen.add(res)
            assert grid.predict_mb(grid._area(bboxes["bbox_l93"]), res) <= CALC_MAX_MB
    assert seen <= {5.0, 10.0}
    assert not refused or min(refused) > 13      # rien de refuse en dessous


def test_explicit_resolution_is_kept_or_refused():
    assert _pick(1, 1, res=5.0)[1] == 5.0
    with pytest.raises(GridTooLargeError, match="1 m"):
        _pick(9, 9, res=1.0)


def test_fine_resolution_follows_the_area():
    box = lambda km: {"xmin": 0, "ymin": 0, "xmax": km * 1000, "ymax": km * 1000}
    assert grid.fine_resolution(box(1)) == 1.0
    assert grid.fine_resolution(box(30)) is None


def test_hybrid_leg_reads_the_edition():
    # une emprise pas alignee au km renvoyait le raccord hybride vers l'IGN
    b = _pick(1.234, 0.777)[0]["bbox_l93"]
    assert all(v % 1000 == 0 for v in b.values())


@pytest.mark.parametrize("ratio", [5.0, 2.5])
def test_corridor_cells_line_up(ratio):
    # 5 m vers 2 m : rapport pas entier, les fenetres partaient de travers
    size = int(40 * ratio)
    win, idx = path_stage._finer(slice(13, 27), 10, size, ratio)
    for fine, coarse in zip(range(win.start, win.stop), idx):
        assert 10 + (fine + 0.5) / ratio == pytest.approx(13 + coarse + 0.5, abs=0.5 + 0.5 / ratio)
    assert win.start <= 3 * ratio and win.stop >= 17 * ratio
    assert np.all(np.diff(idx) >= 0)
