# chargement index.json, sync SQLite, hot reload

import os
import json
import logging

from alpineroute.config import GPX_DIR, GPX_INDEX_PATH, DB_PATH, LOCAL_GPX_DIR
from alpineroute.db.schema import get_connection
from alpineroute.alpine import imports
from alpineroute.alpine.grades import GRADE_ORDINAL
from alpineroute.alpine.routes import (
    LOCAL_PREFIX, compute_stats, gpx_path, load_gpx, route_to_geojson, with_relief,
)
from alpineroute.utils import haversine_km

logger = logging.getLogger(__name__)


def _read_index(path, messages):
    if not os.path.isfile(path):
        logger.warning("index.json absent: %s", path)
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        logger.warning("erreur lecture index.json: %s", e)
        data = None
    if not isinstance(data, list):
        messages.append(imports.message("unreadable"))
        return []
    valid = []
    for i, entry in enumerate(data, 1):
        if not isinstance(entry, dict) or not entry.get("gpx_file") or entry.get("type") not in ("route", "segment"):
            messages.append(imports.message("entry", n=i))
        elif no := imports.refusal(entry):
            messages.append(no)
        else:
            valid.append(entry)
            if note := imports.cost_note(entry):
                messages.append(note)
    return valid


def load_index(path=None, messages=None):
    """Entrees valides de l'index, et de la bibliotheque privee si ce PC en a une.
    messages : liste completee par ce qui est refuse ou change, et pourquoi."""
    messages = [] if messages is None else messages
    start = len(messages)
    valid = _read_index(path or GPX_INDEX_PATH, messages)
    if path is None and LOCAL_GPX_DIR:
        valid += [{**e, "gpx_file": LOCAL_PREFIX + e["gpx_file"]}
                  for e in _read_index(os.path.join(LOCAL_GPX_DIR, "index.json"), messages)]
    for m in messages[start:]:
        logger.warning("import: %s", m["message"])
    return valid


def _place(name):
    return name.split(" (")[0].strip()


def course_name(gpx_file, first, last):
    """Nom d'une course a l'ecran, dans le sens de la marche. first, last : (lat, lon) ou l'on y entre et ou l'on en sort."""
    entry = next((e for e in load_index() if e["gpx_file"] == gpx_file), None)
    if entry is None:
        return "Course connue"
    if entry["type"] == "route":
        return ", ".join(v for v in (entry.get("summit"), entry.get("voie")) if v) or "Course connue"
    ends = [_place(entry.get(k) or "") for k in ("start_name", "end_name")]
    if not all(ends):
        return "Course connue"
    parts = load_gpx(gpx_path(gpx_file, GPX_DIR), entry.get("origin") != "recorded")
    if parts:
        a, b = parts[0][0], parts[-1][-1]
        def along(p):
            return haversine_km(p[0], p[1], a[0], a[1]) - haversine_km(p[0], p[1], b[0], b[1])
        if along(first) > along(last):
            ends.reverse()
    return " vers ".join(ends)


def _with_relief(parts):
    """with_relief sur chaque morceau. -> (morceaux, D+ total, None si aucune altitude)"""
    done = [with_relief(p) for p in parts]
    ups = [up for _, up in done if up is not None]
    return [p for p, _ in done], sum(ups) if ups else None


def sync_to_sqlite(entries, db_path=None, messages=None):
    """Full replace: DELETE + INSERT pour routes et segments."""
    messages = [] if messages is None else messages
    if db_path is None:
        db_path = DB_PATH

    conn = get_connection(db_path)
    n_routes = 0
    n_segments = 0
    n_skipped = 0

    try:
        conn.execute("DELETE FROM alpine_routes")
        conn.execute("DELETE FROM terrain_segments")

        for entry in entries:
            gpx_file = entry["gpx_file"]
            parts = load_gpx(gpx_path(gpx_file, GPX_DIR), entry.get("origin") != "recorded")
            if parts is None:
                n_skipped += 1
                messages.append(imports.message("file", file=gpx_file))
                continue
            if len(parts) > 1:
                messages.append(imports.message("cut", file=gpx_file, n=len(parts)))

            dist_m = sum(compute_stats(p)[0] for p in parts)
            parts, dplus_m = _with_relief(parts)
            if dplus_m is None:
                logger.warning("%s : aucune altitude, ni fichier ni relief", gpx_file)
            start = parts[0][0]
            end = parts[-1][-1]

            if entry["type"] == "route":
                geojson = route_to_geojson(entry, parts, dplus_m)
                grade = entry.get("grade")
                grade_ord = GRADE_ORDINAL.get(grade)

                conn.execute("""
                    INSERT INTO alpine_routes
                        (gpx_path, massif, summit, voie, grade, grade_ord,
                         distance_m, dplus_m, start_lat, start_lon, end_lat, end_lon,
                         geojson, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    gpx_file, entry.get("massif"), entry.get("summit"),
                    entry.get("voie"), grade, grade_ord,
                    round(dist_m, 1), None if dplus_m is None else round(dplus_m, 1),
                    start[0], start[1], end[0], end[1],
                    json.dumps(geojson), entry.get("notes"),
                ))
                n_routes += 1

            elif entry["type"] == "segment":
                geojson = route_to_geojson(entry, parts, dplus_m)
                conn.execute("""
                    INSERT INTO terrain_segments
                        (gpx_path, start_name, end_name, segment_type,
                         trail_cost, distance_m, dplus_m,
                         start_lat, start_lon, end_lat, end_lon,
                         geojson, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    gpx_file, entry.get("start_name"), entry.get("end_name"),
                    entry.get("segment_type"), entry.get("trail_cost"),
                    round(dist_m, 1), None if dplus_m is None else round(dplus_m, 1),
                    start[0], start[1], end[0], end[1],
                    json.dumps(geojson),
                    entry.get("notes"),
                ))
                n_segments += 1

        conn.commit()
    finally:
        conn.close()

    summary = {"routes": n_routes, "segments": n_segments, "skipped": n_skipped}
    logger.info("sync index: %d routes, %d segments, %d skipped", n_routes, n_segments, n_skipped)
    return summary


def reload_index(db_path=None):
    """Wrapper: load_index + sync_to_sqlite + rebuild graphe GPX.
    Le graphe est construit avant de toucher a SQLite et publie apres : s'il echoue,
    la base et le graphe restent ceux d'avant, ensemble."""
    from alpineroute.routing.gpx_graph import build_gpx_network, loose_ends, rebuild_gpx_graph
    messages = []
    entries = load_index(messages=messages)
    net = build_gpx_network(entries)   # s'il plante, rien n'est touche
    result = sync_to_sqlite(entries, db_path=db_path, messages=messages)
    messages += loose_ends(entries)
    graph_info = rebuild_gpx_graph(network=net)
    logger.info("gpx graph: %s", graph_info)
    result["gpx_graph"] = graph_info
    result["messages"] = messages
    return result
