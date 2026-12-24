# edition de donnees : lecture du manifeste, emprise, couches OSM sans reseau
import json

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from alpineroute.cost import barriers, trails
from alpineroute.dem import edition
from alpineroute.routing import profile
from alpineroute.utils import DataNotFoundError

BBOX = {"xmin": 1001000, "ymin": 6541000, "xmax": 1002000, "ymax": 6542000}
TRAIL_TAGS = ["highway", "surface", "tracktype", "sac_scale", "foot", "access"]
BARRIER_TAGS = ["waterway", "highway", "bridge", "ford", "natural"]


def _fgb(path, tags, rows):
    gdf = gpd.GeoDataFrame([{**{t: r.get(t, "") for t in tags}, "geometry": LineString(r["xy"])} for r in rows],
                           crs="EPSG:2154")
    gdf.to_file(path, driver="FlatGeobuf")


@pytest.fixture
def osm_edition(edition_dir):
    osm = edition_dir / "v1" / "osm"
    osm.mkdir(parents=True)
    on = [(1001002, 6541990), (1001018, 6541990)]
    far = [(1050000, 6500000), (1050010, 6500000)]
    _fgb(osm / "trails.fgb", TRAIL_TAGS, [{"highway": "path", "sac_scale": "mountain_hiking", "xy": on},
                                          {"highway": "via_ferrata", "xy": on}, {"highway": "path", "xy": far}])
    _fgb(osm / "barriers.fgb", BARRIER_TAGS, [{"natural": "cliff", "xy": on}, {"waterway": "river", "xy": far}])
    (osm / "via_ferrata_ids.json").write_text(json.dumps({"way_ids": [7, 9]}))
    (edition_dir / "v1" / "manifest.json").write_text(
        json.dumps({"osm": {"bbox_wgs84": [6.0, 45.0, 7.5, 46.5]}}))
    (edition_dir / "current.txt").write_text("v1\n")
    return edition_dir


def test_no_edition():
    assert edition.component("osm") is None and edition.signature() == ""
    with pytest.raises(DataNotFoundError):
        trails.load_trails(BBOX)
    assert trails.get_trail_gdf(BBOX) is None


def test_layers_read_by_bbox(osm_edition, fake_transform):
    assert len(trails.load_trails(BBOX)) == 2
    assert len(barriers.load_barriers(BBOX)) == 1
    # via ferrata presente dans la donnee, jamais comptee comme sentier
    assert list(trails.get_trail_gdf(BBOX)["trail_class"]) == ["trail_t1t2"]
    r = trails.get_trail_cost(BBOX, fake_transform, (20, 20))
    assert r[10, 10] < 1.0 <= r[0, 0]
    assert np.any(barriers.get_barrier_masks(BBOX, fake_transform, (20, 20))["cliff_mask"])


def test_outside_extent_raises(osm_edition):
    far = {"xmin": 700000, "ymin": 6600000, "xmax": 701000, "ymax": 6601000}
    with pytest.raises(DataNotFoundError):
        barriers.load_barriers(far)


def test_via_ferrata_from_edition(osm_edition):
    assert profile.via_ferrata_way_ids() == {7, 9}


def test_signature_follows_manifest(osm_edition):
    s1 = edition.signature()
    (osm_edition / "v2").mkdir()
    (osm_edition / "v2" / "manifest.json").write_text("{}")
    (osm_edition / "current.txt").write_text("v2")
    assert edition.signature() not in ("", s1)


def test_cliff_open_under_trail(osm_edition, fake_transform):
    from unittest.mock import patch
    from alpineroute import pipeline
    from tests._synth import fake_req
    ctx = pipeline.Ctx(req=fake_req(), start=None, end=None, profile=None, max_diff=None,
                       progress=pipeline.ProgressReporter())
    _, masks, _ = pipeline._osm_layers(ctx, BBOX, fake_transform, (20, 20))
    assert ctx.degraded == [] and not masks["barrier_mask"][10, 10]
    # pareil pour une riviere passee par un sentier sans pont dans osm
    river = np.ones((20, 20), bool)
    empty = np.zeros((20, 20), bool)
    with patch("alpineroute.pipeline.get_barrier_masks", return_value={
            "barrier_mask": river, "stream_mask": empty, "cliff_mask": empty}):
        _, masks, _ = pipeline._osm_layers(ctx, BBOX, fake_transform, (20, 20))
    assert not masks["barrier_mask"][10, 10] and masks["barrier_mask"][0, 0]
    with patch("alpineroute.pipeline.get_trail_cost", return_value=np.ones((20, 20), np.float32)):
        _, masks, _ = pipeline._osm_layers(ctx, BBOX, fake_transform, (20, 20))
    assert masks["barrier_mask"][10, 10]


# ---- extraction OSM ----

def _script(name):
    import importlib
    import os
    import sys
    p = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)
    return importlib.import_module(name)


def test_osm_underground_ways_skipped():
    bo = pytest.importorskip("osmium") and _script("build_osm")
    assert bo.underground({"highway": "trunk", "tunnel": "yes"})
    assert bo.underground({"waterway": "stream", "tunnel": "culvert"})
    assert not bo.underground({"highway": "path"})
    assert not bo.underground({"highway": "path", "tunnel": "building_passage"})
