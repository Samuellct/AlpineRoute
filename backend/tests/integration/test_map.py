# fichiers de la carte : lus par morceaux, jamais recompresses, absents sans bruit
import json
import os
import sys
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from alpineroute.api import main, tiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
import _pmtiles  # noqa: E402

DATA = {(z, x, y): bytes([z, x, y]) * 400 for z in range(6) for x in range(2 ** z) for y in range(2 ** z)}


@pytest.fixture
def client(tmp_path):
    folder = tmp_path / "v1" / "map"
    folder.mkdir(parents=True)
    _pmtiles.write(str(folder / "relief.pmtiles"), DATA, (5.3, 43.6, 8.0, 46.6), (6.87, 45.88, 12), {"name": "essai"})
    (folder / "manifest.json").write_text(json.dumps({
        "relief": {"bytes": 1, "bounds": [5, 43, 8, 46], "fine_bounds": [6, 45, 7, 46], "date": "2026-01-01", "sources": {}, "licence": ""},
        "basemap": {"bounds": []}}), encoding="utf-8")
    with patch.object(tiles, "EDITION_DIR", str(tmp_path)), patch.object(tiles.edition, "version", lambda: "v1"):
        yield TestClient(main.app, base_url="http://localhost")


def test_only_present_files_are_told(client):
    assert list(client.get("/v1/map").json()) == ["relief"]
    r = client.get("/v1/map/basemap.pmtiles")
    assert r.status_code == 404 and r.json()["code"] == "map_not_found"
    assert client.get("/v1/map/manifest.json").status_code == 404
    assert client.get("/v1/map/..%2F..%2Fv1.pmtiles").status_code == 404


def test_no_edition_no_map(client):
    with patch.object(tiles.edition, "version", lambda: None):
        assert client.get("/v1/map").json() == {}
        assert client.get("/v1/map/relief.pmtiles").status_code == 404


def test_ranges_arrive_untouched(client):
    whole = client.get("/v1/map/relief.pmtiles", headers={"Accept-Encoding": "gzip"}).content
    assert whole[:8] == b"PMTiles\x03"
    r = client.get("/v1/map/relief.pmtiles", headers={"Range": "bytes=100-5099", "Accept-Encoding": "gzip"})
    assert r.status_code == 206 and r.headers["content-range"] == f"bytes 100-5099/{len(whole)}"
    assert r.content == whole[100:5100] and r.headers["etag"]


def test_archive_reads_back(tmp_path):
    """Lecture naive d'apres la norme : chaque tuile se retrouve a sa place."""
    import gzip
    import struct
    p = str(tmp_path / "a.pmtiles")
    _pmtiles.write(p, DATA, (0, 0, 1, 1), (0, 0, 1), {})
    raw = open(p, "rb").read()
    v = struct.unpack("<11Q", raw[8:96])

    def ints(b):
        n = shift = 0
        for x in b:
            n |= (x & 127) << shift
            shift += 7
            if x < 128:
                yield n
                n = shift = 0

    def directory(b):
        it = ints(gzip.decompress(b))
        n = next(it)
        ids, last = [], 0
        for _ in range(n):
            last += next(it)
            ids.append(last)
        runs, lens, offs = [next(it) for _ in range(n)], [next(it) for _ in range(n)], []
        for i in range(n):
            o = next(it)
            offs.append(offs[-1] + lens[i - 1] if o == 0 else o - 1)
        return zip(ids, offs, lens, runs)

    found = {}
    for i, o, n, run in directory(raw[v[0]:v[0] + v[1]]):
        for i2, o2, n2, _ in ([(i, o, n, run)] if run else directory(raw[v[4] + o:v[4] + o + n])):
            found[i2] = raw[v[6] + o2:v[6] + o2 + n2]
    assert found == {_pmtiles.tile_id(*k): d for k, d in DATA.items()}
    assert [_pmtiles.tile_id(*k) for k in ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0), (2, 0, 0))] == [0, 1, 2, 3, 4, 5]
