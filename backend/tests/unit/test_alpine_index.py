# tests index.json loading, sync SQLite, reload
import json
import pytest
from unittest.mock import patch

from alpineroute.alpine.index import load_index, sync_to_sqlite, reload_index
from alpineroute.db.schema import get_connection

MINI_GPX = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="test">
  <trk><name>test</name><trkseg>
    <trkpt lat="45.8326" lon="6.8652"><ele>3200</ele></trkpt>
    <trkpt lat="45.8340" lon="6.8670"><ele>3250</ele></trkpt>
    <trkpt lat="45.8355" lon="6.8690"><ele>3300</ele></trkpt>
  </trkseg></trk>
</gpx>
"""


@pytest.fixture
def gpx_tree(tmp_path):
    """Arborescence GPX + index.json dans tmp_path."""
    gpx_dir = tmp_path / "gpx"
    gpx_dir.mkdir()
    mb_dir = gpx_dir / "mont-blanc"
    mb_dir.mkdir()
    gpx_file = mb_dir / "cosmiques.gpx"
    gpx_file.write_text(MINI_GPX, encoding="utf-8")

    index = [
        {
            "type": "route",
            "gpx_file": "mont-blanc/cosmiques.gpx",
            "massif": "Mont-Blanc",
            "summit": "Aiguille du Midi",
            "voie": "Cosmiques",
            "grade": "AD",
            "activity": "alpinism", "season": "summer", "origin": "drawn",
        },
    ]
    index_path = gpx_dir / "index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")

    return {
        "gpx_dir": str(gpx_dir),
        "index_path": str(index_path),
        "gpx_file": str(gpx_file),
    }


class TestLoadIndex:
    def test_valid(self, gpx_tree):
        entries = load_index(gpx_tree["index_path"])
        assert len(entries) == 1
        assert entries[0]["type"] == "route"
        assert entries[0]["gpx_file"] == "mont-blanc/cosmiques.gpx"

    def test_missing_file(self, tmp_path):
        result = load_index(str(tmp_path / "nope.json"))
        assert result == []

    def test_invalid_entries_skipped(self, tmp_path):
        idx = tmp_path / "index.json"
        data = [
            {"type": "route", "gpx_file": "ok.gpx", "grade": "T3", "activity": "alpinism", "season": "summer", "origin": "drawn"},
            {"nope": True},  # pas de type/gpx_file
            {"type": "badtype", "gpx_file": "x.gpx"},  # type invalide
        ]
        idx.write_text(json.dumps(data), encoding="utf-8")
        entries = load_index(str(idx))
        assert len(entries) == 1


class TestSyncToSqlite:
    def test_one_route(self, gpx_tree, tmp_db):
        entries = load_index(gpx_tree["index_path"])
        with patch("alpineroute.alpine.index.GPX_DIR", gpx_tree["gpx_dir"]):
            result = sync_to_sqlite(entries, db_path=tmp_db)

        assert result["routes"] == 1
        assert result["segments"] == 0
        assert result["skipped"] == 0

        # verif en base
        conn = get_connection(tmp_db)
        conn.row_factory = lambda c, r: {col[0]: r[i] for i, col in enumerate(c.description)}
        row = conn.execute("SELECT * FROM alpine_routes").fetchone()
        conn.close()
        assert row["summit"] == "Aiguille du Midi"
        assert row["grade"] == "AD"
        assert row["distance_m"] > 0
        assert row["dplus_m"] == 100.0

    def test_relief_replaces_the_file(self, gpx_tree, tmp_db, monkeypatch):
        # versant regulier de 0,2 m par m vers l'est, quoi que dise le fichier
        from alpineroute.alpine import routes
        relief = lambda xy: {"dem": 0.2 * (xy[:, 0] - 990000)}
        monkeypatch.setattr(routes, "sample_line", relief)
        with patch("alpineroute.alpine.index.GPX_DIR", gpx_tree["gpx_dir"]):
            sync_to_sqlite(load_index(gpx_tree["index_path"]), db_path=tmp_db)
        conn = get_connection(tmp_db)
        dplus, geojson = conn.execute("SELECT dplus_m, geojson FROM alpine_routes").fetchone()[:]
        conn.close()
        z = [c[2] for c in json.loads(geojson)["geometry"]["coordinates"]]
        assert dplus == pytest.approx(z[-1] - z[0], abs=5) and 40 < dplus < 70
        assert json.loads(geojson)["properties"]["dplus_m"] == dplus

    def test_no_altitude_at_all_is_unknown(self, gpx_tree, tmp_db):
        import re
        with open(gpx_tree["gpx_file"], "w", encoding="utf-8") as f:
            f.write(re.sub("<ele>.*?</ele>", "", MINI_GPX))
        with patch("alpineroute.alpine.index.GPX_DIR", gpx_tree["gpx_dir"]):
            sync_to_sqlite(load_index(gpx_tree["index_path"]), db_path=tmp_db)
        conn = get_connection(tmp_db)
        assert conn.execute("SELECT dplus_m FROM alpine_routes").fetchone()[0] is None
        conn.close()

    def test_missing_gpx_skipped(self, tmp_path, tmp_db):
        entries = [{"type": "route", "gpx_file": "ghost.gpx", "massif": "X"}]
        with patch("alpineroute.alpine.index.GPX_DIR", str(tmp_path)):
            result = sync_to_sqlite(entries, db_path=tmp_db)
        assert result["skipped"] == 1
        assert result["routes"] == 0

    def test_resync_replaces(self, gpx_tree, tmp_db):
        entries = load_index(gpx_tree["index_path"])
        with patch("alpineroute.alpine.index.GPX_DIR", gpx_tree["gpx_dir"]):
            sync_to_sqlite(entries, db_path=tmp_db)
            # re-sync: doit remplacer, pas dupliquer
            sync_to_sqlite(entries, db_path=tmp_db)

        conn = get_connection(tmp_db)
        count = conn.execute("SELECT COUNT(*) FROM alpine_routes").fetchone()[0]
        conn.close()
        assert count == 1


class TestReloadIndex:
    def test_returns_summary(self, gpx_tree, tmp_db):
        with patch("alpineroute.alpine.index.GPX_DIR", gpx_tree["gpx_dir"]), \
             patch("alpineroute.alpine.index.GPX_INDEX_PATH", gpx_tree["index_path"]):
            result = reload_index(db_path=tmp_db)
        assert "routes" in result
        assert "segments" in result
        assert "skipped" in result


def _gpx(path, body):
    path.write_text(f'<?xml version="1.0"?><gpx version="1.1" creator="t">{body}</gpx>', encoding="utf-8")


def _pts(tag, lats, lon=6.87):
    return "".join(f'<{tag} lat="{la:.5f}" lon="{lon}"/>' for la in lats)


GOOD = {"type": "route", "gpx_file": "a.gpx", "activity": "alpinism", "season": "summer", "grade": "PD", "origin": "recorded"}


@pytest.mark.parametrize("change, code, word", [
    ({"activity": "ski"}, "ski", "ski"), ({"season": "winter"}, "winter", "hiver"),
    ({"season": None}, "missing", "saison"), ({"activity": ""}, "missing", "activité"),
    ({"grade": None}, "missing", "cotation"), ({"origin": None}, "missing", "origine"),
    ({"grade": "XX"}, "value", "cotation"), ({"grade": "K2"}, "value", "cotation"), ({"origin": "gps"}, "value", "origine"),
])
def test_refused_with_a_reason(tmp_path, change, code, word):
    (tmp_path / "index.json").write_text(json.dumps([{**GOOD, **change}, GOOD]), encoding="utf-8")
    told = []
    assert load_index(str(tmp_path / "index.json"), told) == [GOOD]
    assert [(m["code"], m["file"], m["refused"]) for m in told] == [(code, "a.gpx", True)] and word in told[0]["message"]


def test_via_ferrata_scale_and_weight_out_of_bounds(tmp_path):
    iron = {**GOOD, "type": "segment", "segment_type": "via_ferrata", "grade": "K2", "trail_cost": 0.4}
    (tmp_path / "index.json").write_text(json.dumps([iron]), encoding="utf-8")
    told = []
    assert load_index(str(tmp_path / "index.json"), told) == [iron]
    assert told[0]["message"] == "a.gpx : poids 0,4 ramené à 0,5 (bornes 0,5 à 0,95)."


def test_reload_tells_holes_loose_ends_and_empty_files(tmp_path, tmp_db):
    step = 0.0002       # 22 m
    a = [45.93 + i * step for i in range(10)]
    _gpx(tmp_path / "a.gpx", f"<trk><trkseg>{_pts('trkpt', a[:5] + [x + 0.005 for x in a[5:]])}</trkseg></trk>")
    _gpx(tmp_path / "b.gpx", f"<rte>{_pts('rtept', [a[0] - 0.0002 - i * step for i in range(5)])}</rte>")    # a 22 m de a
    _gpx(tmp_path / "c.gpx", "")
    entries = [{**GOOD, "gpx_file": f"{n}.gpx"} for n in "abc"]
    (tmp_path / "index.json").write_text(json.dumps(entries), encoding="utf-8")
    with patch("alpineroute.alpine.index.GPX_DIR", str(tmp_path)), patch("alpineroute.alpine.routes.GPX_DIR", str(tmp_path)), \
         patch("alpineroute.alpine.index.GPX_INDEX_PATH", str(tmp_path / "index.json")):
        r = reload_index(db_path=tmp_db)
    assert (r["routes"], r["skipped"], r["gpx_graph"]["n_components"]) == (2, 1, 3)
    assert {m["message"] for m in r["messages"]} == {
        "a.gpx : trace coupée en 2 morceaux, il manque des points entre eux.",
        "a.gpx : extrémité à 22 m de b.gpx, pas raccordée. Il faut 12 m au plus.",
        "b.gpx : extrémité à 22 m de a.gpx, pas raccordée. Il faut 12 m au plus.",
        "c.gpx : refusée, fichier GPX absent, vide ou illisible."}


def test_private_library_is_added(gpx_tree, tmp_path):
    (tmp_path / "index.json").write_text(json.dumps([GOOD]), encoding="utf-8")
    from alpineroute.alpine import routes
    with patch("alpineroute.alpine.index.GPX_INDEX_PATH", gpx_tree["index_path"]), \
         patch("alpineroute.alpine.index.LOCAL_GPX_DIR", str(tmp_path)), patch.object(routes, "LOCAL_GPX_DIR", str(tmp_path)):
        assert [e["gpx_file"] for e in load_index()] == ["mont-blanc/cosmiques.gpx", "local/a.gpx"]
        assert routes.gpx_path("local/a.gpx") == str(tmp_path / "a.gpx")


def test_course_name_follows_the_walk(monkeypatch):
    from alpineroute.alpine import index
    entries = [{"type": "segment", "gpx_file": "s.gpx", "start_name": "Midi (sommet)", "end_name": "Helbronner"},
               {"type": "route", "gpx_file": "r.gpx", "summit": "Verte", "voie": "depuis les Grands Montets"}]
    monkeypatch.setattr(index, "load_index", lambda: entries)
    monkeypatch.setattr(index, "load_gpx", lambda *a: [[(45.88, 6.88, None), (45.84, 6.93, None)]])
    south, north = (45.845, 6.93), (45.875, 6.89)
    assert index.course_name("s.gpx", north, south) == "Midi vers Helbronner"
    assert index.course_name("s.gpx", south, north) == "Helbronner vers Midi"
    assert index.course_name("r.gpx", south, north) == "Verte, depuis les Grands Montets"
    assert index.course_name("absente.gpx", south, north) == "Course connue"
