# altitudes jamais a 0 par defaut + decalage demi-pixel
# repris des tests de repro des altitudes nulles, version "attendu"

import os
import tempfile

import numpy as np
import pytest
from rasterio.transform import from_origin

from alpineroute.config import NODATA_VALUE
from alpineroute.routing import hybrid
from alpineroute.alpine.routes import load_gpx, compute_stats
from alpineroute.routing.gpx_graph import _estimate_tobler_time
from alpineroute.utils import (
    wgs84_to_pixel, pixel_to_l93, l93_to_wgs84, compute_path_stats,
    RouteNotFoundError,
)

VR = {
    "coords": [(45.9237, 6.8694), (45.9260, 6.8900), (45.9294, 6.9178)],
    "distance_km": 7.141,
    "duration_s": 10260,
    "elevations": [1044.6, 1450.0, 1876.4],
    "elevation_source": "valhalla",
    "maneuvers": [{"begin_shape_index": 0, "end_shape_index": 2, "length_km": 7.141}],
}


def _z(feat):
    return [p[2] for p in feat["geometry"]["coordinates"]]


def _write_gpx(body):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "t.gpx")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0"?><gpx version="1.1" creator="t"><trk><trkseg>'
                 + body + '</trkseg></trk></gpx>')
    return p


def test_network_feature_real_z():
    f = hybrid.valhalla_to_geojson_feature(VR)
    assert all(z > 1000 for z in _z(f))
    assert f["properties"]["dplus_m"] == 832 and f["properties"]["dminus_m"] == 0


def test_hybrid_dplus_both_parts():
    raster = {"geometry": {"coordinates": [[6.9178, 45.9294, 1913.0], [6.919, 45.9294, 1950.0]]},
              "properties": {"distance_km": 0.1, "dplus_m": 37, "dminus_m": 0, "time_tobler_h": 0.1}}
    f = hybrid.assemble_route(VR["coords"], raster, (45.9294, 6.9178), valhalla_stats=VR)
    assert 0 not in _z(f)
    assert f["properties"]["dplus_m"] == 832 + 37


def test_gpx_hybrid_approach_egress_z():
    gpx = {"gpx_coords": [(45.9294, 6.9178, 1913.0), (45.9304, 6.9178, 1940.0)],
           "distance_km": 0.11, "dplus_m": 27, "dminus_m": 0, "gpx_sources": ["t"]}
    f = hybrid.assemble_gpx_route(VR, gpx, VR)
    assert 0 not in _z(f)
    assert f["properties"]["dplus_m"] == 27 + 832 * 2


def test_bridge_keeps_z():
    # pont sur les 2 derniers sommets, altitudes du MNT
    br = {"coords_wgs84": [(45.9260, 6.8900), (45.928, 6.90), (45.9294, 6.9178)],
          "elevations": [1450.0, 1600.0, None]}
    det = [{"maneuver_index": 0}]
    vr = {**VR, "maneuvers": [{"begin_shape_index": 1, "end_shape_index": 2, "length_km": 3}]}
    merged = hybrid.apply_bridges(vr, det, [br])
    z = _z(hybrid.valhalla_to_geojson_feature(merged))
    assert z == [1044.6, 1450.0, 1600.0, None]
    assert 0 not in z


def test_bridge_dem_nodata_is_none():
    dem = np.full((3, 3), 1500.0)
    dem[1, 1] = NODATA_VALUE
    assert hybrid._dem_values(dem, [0, 1], [0, 1]) == [1500.0, None]


def test_gpx_without_ele_is_none():
    p = _write_gpx('<trkpt lat="45.92" lon="6.87"/><trkpt lat="45.93" lon="6.88"/>')
    pts = load_gpx(p)
    os.remove(p)
    assert [a for _, _, a in pts] == [None, None]


def test_gpx_partial_ele_dplus_not_2000():
    # 1er point sans <ele> : avant on lisait 0 puis 2000 -> D+ = 2000
    p = _write_gpx('<trkpt lat="45.92" lon="6.87"/>'
                   '<trkpt lat="45.921" lon="6.87"><ele>2000</ele></trkpt>'
                   '<trkpt lat="45.922" lon="6.87"><ele>2010</ele></trkpt>')
    pts = load_gpx(p)
    os.remove(p)
    _, dplus = compute_stats(pts)
    assert dplus == pytest.approx(10)


def test_gpx_without_ele_dplus_zero():
    p = _write_gpx('<trkpt lat="45.92" lon="6.87"/><trkpt lat="45.93" lon="6.88"/>')
    pts = load_gpx(p)
    os.remove(p)
    _, dplus = compute_stats(pts)
    assert dplus == 0
    # duree estimee a plat, pas de crash
    assert _estimate_tobler_time(pts) > 0


def test_path_stats_nodata_not_counted():
    dem = np.array([[1000.0, NODATA_VALUE, 1010.0]])
    tr = from_origin(1000000, 6500000, 1.0, 1.0)
    path = np.array([[0, 0], [0, 1], [0, 2]])
    stats, arrays = compute_path_stats(path, dem, tr)
    # les 2 pas touchent un NODATA : D+ ignore, pas 10000 m
    assert stats["dplus"] == 0
    assert np.isnan(arrays["elevations"][1])


class TestHalfPixel:
    def test_roundtrip_zero_offset(self):
        tr = from_origin(1000000, 6500000, 1.0, 1.0)
        rows, cols = np.array([3, 10, 41]), np.array([7, 22, 5])
        xs, ys = pixel_to_l93(rows, cols, tr)
        for r, c, x, y in zip(rows, cols, xs, ys):
            lon, lat = l93_to_wgs84(x, y)
            r2, c2, _, _ = wgs84_to_pixel(lat, lon, tr, (100, 100))
            assert (r2 - r, c2 - c) == (0, 0)

    def test_center_of_cell(self):
        tr = from_origin(1000000, 6500000, 1.0, 1.0)
        xs, ys = pixel_to_l93([0], [0], tr)
        assert (xs[0], ys[0]) == (1000000.5, 6499999.5)

    def test_point_in_cell_maps_to_that_cell(self):
        # point a 0.7 px du coin : cellule 0, round() donnait 1
        tr = from_origin(1000000, 6500000, 1.0, 1.0)
        lon, lat = l93_to_wgs84(1000000.7, 6499999.7)
        r, c, _, _ = wgs84_to_pixel(lat, lon, tr, (10, 10))
        assert (r, c) == (0, 0)


class TestNoOkWithEmptyRoute:
    def _run(self, monkeypatch, route):
        from alpineroute import pipeline
        monkeypatch.setattr(pipeline, "_run_pipeline",
                            lambda req, cb=None, layers=None: {"status": "ok", "route": route})
        return pipeline.run_pipeline(object())

    def test_none_route_raises(self, monkeypatch):
        with pytest.raises(RouteNotFoundError):
            self._run(monkeypatch, None)

    def test_zero_distance_raises(self, monkeypatch):
        r = {"geometry": {"coordinates": [[6.0, 45.0, 1000.0], [6.0, 45.0, 1000.0]]},
             "properties": {"distance_km": 0}}
        with pytest.raises(RouteNotFoundError):
            self._run(monkeypatch, r)

    def test_valid_route_passes(self, monkeypatch):
        r = {"geometry": {"coordinates": [[6.0, 45.0, 1000.0], [6.01, 45.0, 1001.0]]},
             "properties": {"distance_km": 0.8}}
        assert self._run(monkeypatch, r)["route"] is r
