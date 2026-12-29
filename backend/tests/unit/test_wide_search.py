# passage perdu sur la grille grossiere : retrouve a maille fine, sinon l'obstacle est nomme
from types import SimpleNamespace

import numpy as np
import pytest
from rasterio.transform import from_origin

from alpineroute.api.main import _error_info
from alpineroute.api.models import HikerProfile
from alpineroute.stages import path as path_stage
from alpineroute.stages.context import Ctx, ProgressReporter, RasterPass
from alpineroute.utils import RouteNotFoundError

X0, Y0, SIDE = 1001000, 6542000, 1000
BOX = {"bbox_l93": {"xmin": X0, "ymin": Y0 - SIDE, "xmax": X0 + SIDE, "ymax": Y0}, "bbox_wgs84": {}}


@pytest.fixture
def world(monkeypatch):
    """Un mur de 20 m d'est en ouest, et une breche de 6 m, trop etroite a 5 m, si gap."""
    def build(gap, thick=20):
        def raster_pass(ctx, bboxes, res, start, end):
            b = bboxes["bbox_l93"]
            shape = int((b["ymax"] - b["ymin"]) / res), int((b["xmax"] - b["xmin"]) / res)
            y = b["ymax"] - (np.arange(shape[0]) + 0.5) * res
            x = b["xmin"] + (np.arange(shape[1]) + 0.5) * res
            wall = np.repeat((np.abs(y - (Y0 - 500)) < thick / 2)[:, None], shape[1], axis=1)
            if gap and res < 5:
                wall &= ~(np.abs(x - (X0 + 700)) < 3)[None]
            slope = np.where(wall, 50, 10).astype(np.float32)
            terrain = SimpleNamespace(dem=np.zeros(shape, np.float32), slope=slope, dem_res=1.0, coarse=None, barrier_masks=None,
                                      glacier_mask=None, transform=from_origin(b["xmin"], b["ymax"], res, res))
            rc = [(int((b["ymax"] - py) / res), int((px - b["xmin"]) / res)) for px, py in ((X0 + 500, Y0 - 300), (X0 + 500, Y0 - 700))]
            return RasterPass(terrain, np.where(wall, np.inf, 1).astype(np.float32), *rc, res)
        monkeypatch.setattr(path_stage, "raster_pass", raster_pass)
        req = SimpleNamespace(resolution=None, month=7, n_alternatives=0)
        return Ctx(req=req, start=None, end=None, profile=HikerProfile(), max_diff=2, progress=ProgressReporter(), zones=[])
    return build


def test_narrow_passage_is_found(world):
    p, paths = path_stage._solve(world(gap=True), BOX, 5.0, None, None)
    assert p.resolution < 5 and len(paths) == 1


@pytest.mark.parametrize("thick", [20, 300])
def test_real_wall_is_named(world, thick):
    with pytest.raises(RouteNotFoundError) as e:
        path_stage._solve(world(gap=False, thick=thick), BOX, 5.0, None, None)
    assert e.value.blocked["reason"] == "slope"
    status, code, text = _error_info(e.value)
    assert (status, code) == (422, "no_route") and "Bloqué par une pente trop raide au km 0," in text
