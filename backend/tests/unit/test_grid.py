# choix de la maille et de la marge sous budget memoire
import math

import pytest

from alpineroute.dem import grid
from alpineroute.utils import GridTooLargeError, compute_bbox, l93_to_wgs84


def _pick(dx_km, dy_km, res=None, aniso=False):
    x, y = 1_000_300, 6_540_700      # expres pas alignes sur le km
    a = l93_to_wgs84(x, y)[::-1]
    b = l93_to_wgs84(x + dx_km * 1000, y + dy_km * 1000)[::-1]
    return grid.fit_grid(lambda m, r: compute_bbox(a, b, margin_m=m), res, aniso)


def _area(bboxes):
    b = bboxes["bbox_l93"]
    return (b["xmax"] - b["xmin"]) * (b["ymax"] - b["ymin"])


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
            assert 172 + (121 + (193 if res >= 5 else 0)) * _area(bboxes) / res ** 2 / 1e6 <= 1400
    assert seen == {2.0, 5.0, 10.0}
    assert min(refused) > 13      # rien de refuse en dessous


def test_short_route_stays_at_2m():
    _, res = _pick(1.6, 0.4)
    assert res == 2.0


def test_explicit_resolution_is_kept_or_refused():
    assert _pick(1, 1, res=5.0)[1] == 5.0
    with pytest.raises(GridTooLargeError, match="1 m"):
        _pick(6, 2, res=1.0)


def test_precise_mode_has_its_own_budget(monkeypatch):
    area = _area(_pick(1, 1, aniso=True)[0])
    assert grid.predict_mb(area, 2.0, True) <= 4000
    monkeypatch.setattr(grid, "CALC_ANISO_MAX_MB", 1400)
    assert _pick(1, 1, aniso=True)[1] > 2.0


def test_hybrid_leg_reads_the_edition():
    # une emprise pas alignee au km renvoyait le raccord hybride vers l'IGN
    b = _pick(1.234, 0.777)[0]["bbox_l93"]
    assert all(v % 1000 == 0 for v in b.values())
