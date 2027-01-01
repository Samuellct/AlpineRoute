# grilles de neige : classement des pixels, releve, panne de la source
import threading
from datetime import date, timedelta
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from rasterio.transform import from_origin

from alpineroute.api.models import RouteRequest
from alpineroute.snow import scenes
from alpineroute.snow.scenes import BARE, SNOW, UNKNOWN, classify

TR = from_origin(983000, 6551000, 20, 20)


def _one(green, red, swir, scl=5, forest=False):
    a = np.ones((1, 1), np.float32)
    return classify(a * green, a * red, a * swir, np.full((1, 1), scl, np.uint8), np.full((1, 1), forest))[0, 0]


@pytest.mark.parametrize("pixel, expected", [
    ((0.8, 0.8, 0.1), SNOW), ((0.1, 0.15, 0.3), BARE), ((0.10, 0.08, 0.05), UNKNOWN),      # versant sombre : selon le seuil
    ((0.8, 0.8, 0.1, 9), UNKNOWN), ((0.1, 0.15, 0.3, 3), UNKNOWN), ((0.1, 0.05, 0.2, 4, True), UNKNOWN), ((0, 0, 0, 0), UNKNOWN)])
def test_a_pixel_is_bare_only_when_it_is_seen(pixel, expected):
    assert _one(*pixel) == expected


def test_cloud_edge_is_hidden_too():
    a, scl = np.full((1, 20), 0.1, np.float32), np.full((1, 20), 5, np.uint8)
    scl[0, 0] = 9
    out = classify(a, a, a * 3, scl)
    assert (out[0, :4] == UNKNOWN).all() and (out[0, 4:] == BARE).all()


def _item(day, cloud=0):
    return {"properties": {"datetime": f"{day}T10:00:00Z", "eo:cloud_cover": cloud}}


def test_refresh_reads_what_is_new_and_drops_the_old(tmp_path):
    today = date(2026, 7, 26)
    grid = np.ones((3, 3), np.uint8)
    for age in (5, 40):
        scenes.save(today - timedelta(days=age), grid, TR, str(tmp_path))
    found = {"2026-07-24": [_item("2026-07-24")], "2026-07-21": [_item("2026-07-21")]}
    with patch.object(scenes, "SNOW_CACHE_DIR", str(tmp_path)), patch.object(scenes, "grid", return_value=((983000, 6550940, 983060, 6551000), TR, (3, 3))), \
         patch.object(scenes, "search", return_value=found) as asked, patch.object(scenes, "_forest"), \
         patch.object(scenes, "read_day", return_value=grid) as read:
        assert scenes.refresh(today) == 1
    assert read.call_args[0][0] == found["2026-07-24"]
    assert sorted(scenes.stored(str(tmp_path))) == [date(2026, 7, 21), date(2026, 7, 24)]
    assert asked.call_args[0][1:] == (today - timedelta(days=30), today)


def test_a_dead_source_never_stops_the_server():
    stop, calls = threading.Event(), []

    def down(stop=None):
        calls.append(1)
        raise httpx.ConnectError("coupe")
    with patch.object(scenes, "refresh", down), patch.object(stop, "wait", lambda s: calls.append(s) or stop.set()):
        scenes.watch(stop)
    assert calls == [1, scenes.SNOW_RETRY_S]


def test_date_has_to_be_in_the_month():
    spot = dict(start_lat=45.9, start_lon=6.9, end_lat=45.91, end_lon=6.91)
    assert RouteRequest(**spot, month=7, date="2026-07-20").date == date(2026, 7, 20)
    with pytest.raises(ValueError, match="mois"):
        RouteRequest(**spot, month=8, date="2026-07-20")
