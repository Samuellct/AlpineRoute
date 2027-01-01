# bibliotheque de traces pour la carte : geometrie en base, fiche dans l'index

import json

from alpineroute.alpine.index import load_index
from alpineroute.db.schema import get_connection

CARD = ("grade", "origin", "source", "author", "added", "notes")


def _title(e):
    if e["type"] == "route":
        return ", ".join(p for p in (e.get("summit"), e.get("voie")) if p)
    # "Aiguille du Midi (sommet)" : la precision alourdit la carte
    return " vers ".join(p.split(" (")[0] for p in (e.get("start_name"), e.get("end_name")) if p)


def library_geojson(db_path):
    """Courses et liaisons ensemble, chacune avec sa fiche."""
    conn = get_connection(db_path)
    try:
        lines = dict(conn.execute("SELECT gpx_path, geojson FROM alpine_routes UNION SELECT gpx_path, geojson FROM terrain_segments").fetchall())
    finally:
        conn.close()
    features = []
    for e in load_index():
        if not (raw := lines.get(e["gpx_file"])):
            continue
        f = json.loads(raw)
        known = f.get("properties") or {}
        f["properties"] = {"kind": e["type"], "title": _title(e), "distance_m": known.get("distance_m"), "dplus_m": known.get("dplus_m"),
                           **{k: e.get(k) for k in CARD}}
        features.append(f)
    return {"type": "FeatureCollection", "features": features}
