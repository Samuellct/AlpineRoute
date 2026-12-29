# segments terrain connu -- rasterisation GPX custom + merge avec OSM

import json
import logging

import numpy as np
import shapely
from shapely.geometry import LineString
from rasterio.features import rasterize

from alpineroute.config import GPX_DIR, DB_PATH, TRAIL_COST_RANGE, TRAIL_PREFERENCE
from alpineroute.db.schema import get_connection
from alpineroute.alpine.routes import gpx_path, load_gpx
from alpineroute.utils import wgs84_to_l93

logger = logging.getLogger(__name__)


def _line(row):
    """Trace d'un segment en L93, lue dans son GeoJSON."""
    props, line = {}, None
    if row["geojson"]:
        feature = json.loads(row["geojson"])
        props, c = feature["properties"], feature["geometry"]["coordinates"]
        # altitude souvent absente (null) : on ne garde que lon, lat
        line = shapely.multilinestrings([np.array([p[:2] for p in part], float)
                                         for part in (c if feature["geometry"]["type"] == "MultiLineString" else [c])])
    else:       # base d'avant : le trait entre les deux bouts
        line = LineString([(row["start_lon"], row["start_lat"]), (row["end_lon"], row["end_lat"])])
    return props, shapely.transform(line, lambda c: np.c_[wgs84_to_l93(c[:, 0], c[:, 1])])


def load_segments_for_bbox(bbox_l93, db_path=None):
    """Segments qui traversent l'emprise, meme si leurs deux bouts sont dehors."""
    conn = get_connection(db_path or DB_PATH)
    try:
        conn.row_factory = _dict_factory
        rows = conn.execute("""
            SELECT id, gpx_path, segment_type, trail_cost, start_lat, start_lon, end_lat, end_lon, geojson
            FROM terrain_segments
        """).fetchall()
    finally:
        conn.close()
    b = bbox_l93
    area = shapely.box(b["xmin"], b["ymin"], b["xmax"], b["ymax"])
    out = []
    for row in rows:
        props, line = _line(row)
        if line.intersects(area):
            del row["geojson"]
            out.append({**row, "grade": props.get("grade"), "drawn": props.get("origin") != "recorded"})
    return out


def rasterize_segments(segments, transform, out_shape, resolution=1.0):
    """Rasterise les segments GPX custom sur la grille MNT.
    Retourne un float32 (1.0 = pas de segment, < 1.0 = segment)."""
    if not segments:
        return np.ones(out_shape, dtype=np.float32)

    buffered = []
    for seg in segments:
        parts = load_gpx(gpx_path(seg["gpx_path"], GPX_DIR), seg.get("drawn", True))
        if parts is None:
            continue
        line = shapely.multilinestrings([np.c_[wgs84_to_l93(*np.array([(lon, lat) for lat, lon, _ in p]).T)] for p in parts])
        # buffer 4m autour de la trace (avant 2m, trop etroit a 1m de resolution)
        geom = line.buffer(4.0)
        if geom.is_empty:
            continue

        cost = seg.get("trail_cost")
        if cost is None:
            cost = TRAIL_PREFERENCE
        buffered.append((geom, float(np.clip(cost, *TRAIL_COST_RANGE))))

    if not buffered:
        return np.ones(out_shape, dtype=np.float32)

    # tri decroissant: le meilleur cout gagne (ecrase en dernier)
    buffered.sort(key=lambda x: x[1], reverse=True)

    result = rasterize(
        buffered,
        out_shape=out_shape,
        transform=transform,
        fill=1.0,
        dtype=np.float32,
        all_touched=True,
    )

    n_px = np.sum(result < 1.0)
    logger.info("segments terrain: %d segments, %d px rasterises", len(buffered), n_px)
    return result


def merge_trail_layers(osm_trail_cost, segment_trail_cost):
    """Fusionne OSM trails et segments custom: le meilleur cout gagne."""
    if osm_trail_cost is None:
        return segment_trail_cost
    if segment_trail_cost is None:
        return osm_trail_cost
    return np.minimum(osm_trail_cost, segment_trail_cost)


def _dict_factory(cursor, row):
    return {col[0]: row[i] for i, col in enumerate(cursor.description)}
