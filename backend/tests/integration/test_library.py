# traces de la carte : geometrie de la base, fiche de l'index
import json

from fastapi.testclient import TestClient


def test_library_gives_each_trace_its_card(tmp_path, monkeypatch):
    from alpineroute.api import library, main
    from alpineroute.db.schema import get_connection, init_db
    db = str(tmp_path / "a.db")
    init_db(db)
    line = json.dumps({"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[6.9, 45.9], [6.91, 45.91]]}, "properties": {"distance_m": 900.0, "dplus_m": 50.0}})
    conn = get_connection(db)
    conn.execute("INSERT INTO terrain_segments (gpx_path, segment_type, trail_cost, start_lat, start_lon, end_lat, end_lon, geojson) VALUES ('s.gpx', 'glacier', 0.5, 45.9, 6.9, 45.91, 6.91, ?)", (line,))
    conn.commit()
    conn.close()
    monkeypatch.setattr(main, "DB_PATH", db)
    monkeypatch.setattr(library, "load_index", lambda: [
        {"type": "segment", "gpx_file": "s.gpx", "start_name": "Midi (sommet)", "end_name": "Helbronner", "grade": "PD-", "origin": "drawn", "source": "moi", "added": "2026-03-13"},
        {"type": "route", "gpx_file": "absente.gpx", "summit": "Nulle part"}])
    got = TestClient(main.app, base_url="http://localhost").get("/v1/library/geojson").json()["features"]
    assert [f["properties"]["title"] for f in got] == ["Midi vers Helbronner"]
    assert got[0]["properties"] == {"kind": "segment", "title": "Midi vers Helbronner", "distance_m": 900.0, "dplus_m": 50.0, "grade": "PD-",
                                    "origin": "drawn", "source": "moi", "author": None, "added": "2026-03-13", "notes": None}
