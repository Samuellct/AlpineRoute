# memoire d'un calcul : fichiers de relief et reponses du moteur
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from alpineroute.calc_scope import CalcScope, calc_scope, current, open_raster
from alpineroute.routing import valhalla_client as vc


@pytest.fixture
def tiles(tmp_path):
    rng = np.random.default_rng(1)
    out = []
    for i in range(4):
        p, z = str(tmp_path / f"{i}.tif"), rng.random((400, 400), np.float32)
        with rasterio.open(p, "w", driver="GTiff", height=400, width=400, count=1, dtype="float32", tiled=True,
                           blockxsize=128, blockysize=128, compress="deflate", crs="EPSG:2154",
                           transform=from_origin(0, 0, 1, 1)) as ds:
            ds.write(z, 1)
        out.append((p, z))
    return out


def test_opened_once_and_closed_on_error(tiles):
    path = tiles[0][0]
    with patch("alpineroute.calc_scope.rasterio.open", wraps=rasterio.open) as op, pytest.raises(ValueError):
        with calc_scope():
            for _ in range(5):
                with open_raster(path) as ds:
                    ds.read(1)
            raise ValueError
    assert op.call_count == 1 and ds.closed and current() is None


def test_open_files_are_bounded(tiles):
    s = CalcScope(max_open=2)
    first = s.dataset(tiles[0][0])
    s.dataset(tiles[1][0])
    s.dataset(tiles[2][0])
    assert first.closed and len(s._files) == 2
    s.close()
    assert not s._files


def test_two_calculations_read_the_same_as_one(tiles):
    def calc(seed):
        rng, bad = np.random.default_rng(seed), 0
        with calc_scope():
            for _ in range(300):
                p, z = tiles[rng.integers(4)]
                r, c = rng.integers(0, 300, 2)
                with open_raster(p) as ds:
                    bad += not np.array_equal(ds.read(1, window=Window(c, r, 90, 90)), z[r:r + 90, c:c + 90])
        return bad
    with ThreadPoolExecutor(4) as ex:
        assert list(ex.map(calc, range(4))) == [0] * 4


def test_same_question_asked_once_per_calculation():
    ok, down = MagicMock(status_code=200), MagicMock(status_code=500)
    with patch.object(vc.http, "post", side_effect=[ok, down, ok, ok]) as p:
        with calc_scope():
            assert vc.post("/route", {"a": 1, "b": 2}) is vc.post("/route", {"b": 2, "a": 1}) is ok
            assert vc.post("/route", {"a": 2}) is down
            assert vc.post("/route", {"a": 2}) is ok      # une panne se redemande
        with calc_scope():
            vc.post("/route", {"a": 1, "b": 2})
    assert p.call_count == 4
