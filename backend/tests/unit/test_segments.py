# tests segments terrain -- rasterize, merge, load_for_bbox

import os
import pytest
import json
import numpy as np
from unittest.mock import patch
from rasterio.transform import from_origin

from alpineroute.alpine.segments import (
    rasterize_segments, merge_trail_layers, load_segments_for_bbox,
)
from alpineroute.db.schema import init_db, get_connection


@pytest.fixture
def seg_transform():
    # 1m resolution, coin NW pres de Chamonix
    return from_origin(1001000.0, 6542000.0, 1.0, 1.0)


@pytest.fixture
def seg_db(tmp_path):
    db_file = str(tmp_path / "seg_test.db")
    init_db(db_file)
    return db_file


class TestRasterizeSegments:
    def test_empty_returns_ones(self, seg_transform):
        result = rasterize_segments([], seg_transform, (20, 20))
        assert result.shape == (20, 20)
        assert np.all(result == 1.0)

    def test_segment_creates_pixels(self, tmp_path):
        # coords WGS84 (45.9237, 6.87) -> L93 ~(999806, 6543349)
        # transform: coin NW couvre cette zone
        transform = from_origin(999700.0, 6543500.0, 1.0, 1.0)
        gpx_content = """<?xml version="1.0"?>
<gpx version="1.1"><trk><trkseg>
<trkpt lat="45.9237" lon="6.8700"><ele>3000</ele></trkpt>
<trkpt lat="45.9237" lon="6.8710"><ele>3010</ele></trkpt>
</trkseg></trk></gpx>"""
        gpx_dir = str(tmp_path / "gpx")
        os.makedirs(gpx_dir, exist_ok=True)
        with open(os.path.join(gpx_dir, "test_seg.gpx"), "w") as f:
            f.write(gpx_content)

        seg = {
            "gpx_path": "test_seg.gpx",
            "trail_cost": 0.25,
        }
        with patch("alpineroute.alpine.segments.GPX_DIR", gpx_dir):
            result = rasterize_segments([seg], transform, (500, 500))

        # au moins quelques pixels < 1.0
        assert np.any(result < 1.0)
        seg_pixels = result[result < 1.0]
        assert np.allclose(seg_pixels, 0.5)     # ramene dans la borne

    def test_default_cost_if_none(self, seg_transform, tmp_path):
        gpx_content = """<?xml version="1.0"?>
<gpx version="1.1"><trk><trkseg>
<trkpt lat="45.924" lon="6.870"><ele>3000</ele></trkpt>
<trkpt lat="45.924" lon="6.871"><ele>3010</ele></trkpt>
</trkseg></trk></gpx>"""
        gpx_dir = str(tmp_path / "gpx")
        os.makedirs(gpx_dir, exist_ok=True)
        with open(os.path.join(gpx_dir, "seg2.gpx"), "w") as f:
            f.write(gpx_content)

        seg = {"gpx_path": "seg2.gpx", "trail_cost": None}
        # grille qui couvre vraiment la trace (l'ancienne fixture tombait a cote)
        transform = from_origin(999700.0, 6543500.0, 1.0, 1.0)
        with patch("alpineroute.alpine.segments.GPX_DIR", gpx_dir):
            result = rasterize_segments([seg], transform, (500, 500))
        seg_pixels = result[result < 1.0]
        assert len(seg_pixels) > 0
        assert np.allclose(seg_pixels, 0.85)

    def test_best_trail_cost_wins_on_overlap(self, tmp_path):
        gpx = """<?xml version="1.0"?>
<gpx version="1.1"><trk><trkseg>
<trkpt lat="45.9237" lon="6.8700"></trkpt>
<trkpt lat="45.9237" lon="6.8710"></trkpt>
</trkseg></trk></gpx>"""
        gpx_dir = tmp_path / "gpx"
        gpx_dir.mkdir()
        (gpx_dir / "a.gpx").write_text(gpx)
        (gpx_dir / "b.gpx").write_text(gpx)
        segs = [{"gpx_path": "a.gpx", "trail_cost": 0.6}, {"gpx_path": "b.gpx", "trail_cost": 0.9}]
        transform = from_origin(999700.0, 6543500.0, 1.0, 1.0)
        with patch("alpineroute.alpine.segments.GPX_DIR", str(gpx_dir)):
            for order in (segs, segs[::-1]):
                r = rasterize_segments(order, transform, (500, 500))
                assert np.allclose(r[r < 1.0], 0.6)

    def test_missing_or_single_point_gpx_skipped(self, tmp_path, seg_transform):
        gpx_dir = tmp_path / "gpx"
        gpx_dir.mkdir()
        (gpx_dir / "one.gpx").write_text("""<?xml version="1.0"?>
<gpx version="1.1"><trk><trkseg><trkpt lat="45.9237" lon="6.87"></trkpt></trkseg></trk></gpx>""")
        segs = [{"gpx_path": "absent.gpx", "trail_cost": 0.2}, {"gpx_path": "one.gpx", "trail_cost": 0.2}]
        with patch("alpineroute.alpine.segments.GPX_DIR", str(gpx_dir)):
            r = rasterize_segments(segs, seg_transform, (20, 20))
        assert np.all(r == 1.0)


class TestMergeTrailLayers:
    def test_minimum_wins(self):
        a = np.array([[1.0, 0.5], [0.8, 1.0]], dtype=np.float32)
        b = np.array([[0.3, 1.0], [1.0, 0.6]], dtype=np.float32)
        result = merge_trail_layers(a, b)
        expected = np.array([[0.3, 0.5], [0.8, 0.6]], dtype=np.float32)
        np.testing.assert_array_almost_equal(result, expected)

    def test_none_osm(self):
        b = np.ones((5, 5), dtype=np.float32) * 0.5
        result = merge_trail_layers(None, b)
        assert result is b

    def test_none_segments(self):
        a = np.ones((5, 5), dtype=np.float32) * 0.5
        result = merge_trail_layers(a, None)
        assert result is a

    def test_both_none(self):
        result = merge_trail_layers(None, None)
        assert result is None


class TestLoadSegmentsForBbox:
    def test_segment_in_bbox(self, seg_db):
        # inserer un segment dans la bbox
        conn = get_connection(seg_db)
        conn.execute("""
            INSERT INTO terrain_segments
                (gpx_path, segment_type, trail_cost,
                 start_lat, start_lon, end_lat, end_lon)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, ("test.gpx", "trail", 0.3, 45.92, 6.87, 45.93, 6.88))
        conn.commit()
        conn.close()

        # bbox qui contient le segment (L93 autour de Chamonix)
        bbox = {"xmin": 999000, "ymin": 6539000, "xmax": 1003000, "ymax": 6545000}
        segments = load_segments_for_bbox(bbox, db_path=seg_db)
        assert len(segments) == 1
        assert segments[0]["gpx_path"] == "test.gpx"

    def test_segment_outside_bbox(self, seg_db):
        conn = get_connection(seg_db)
        conn.execute("""
            INSERT INTO terrain_segments
                (gpx_path, segment_type, trail_cost,
                 start_lat, start_lon, end_lat, end_lon)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, ("far.gpx", "trail", 0.3, 47.0, 3.0, 47.01, 3.01))
        conn.commit()
        conn.close()

        bbox = {"xmin": 999000, "ymin": 6539000, "xmax": 1003000, "ymax": 6545000}
        segments = load_segments_for_bbox(bbox, db_path=seg_db)
        assert len(segments) == 0

    def test_empty_db(self, seg_db):
        bbox = {"xmin": 999000, "ymin": 6539000, "xmax": 1003000, "ymax": 6545000}
        segments = load_segments_for_bbox(bbox, db_path=seg_db)
        assert len(segments) == 0

    def test_crossing_segment_with_both_ends_outside(self, seg_db):
        from alpineroute.alpine.routes import route_to_geojson
        from alpineroute.utils import l93_to_wgs84
        ends = [l93_to_wgs84(x, 6542000) for x in (990000, 1010000)]
        pts = [(lat, lon, None) for lon, lat in ends]
        geojson = json.dumps(route_to_geojson({"grade": "PD-", "origin": "drawn"}, [pts], 0))
        conn = get_connection(seg_db)
        conn.execute("INSERT INTO terrain_segments (gpx_path, geojson) VALUES (?, ?)", ("x.gpx", geojson))
        conn.commit()
        conn.close()
        near = {"xmin": 999000, "ymin": 6541000, "xmax": 1000000, "ymax": 6543000}
        (s,) = load_segments_for_bbox(near, db_path=seg_db)
        assert s["grade"] == "PD-" and s["drawn"]
        assert load_segments_for_bbox({**near, "ymin": 6542500}, db_path=seg_db) == []
