# proxy nominatim : UA du projet, 1 req/s globale, cache (pas de reseau)

import httpx
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

from tests._synth import mock_client_factory
import alpineroute.geocode as gc

NOMI = [{"display_name": "Chamonix-Mont-Blanc, Haute-Savoie", "lat": "45.92", "lon": "6.87", "osm_id": 1}]


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


@pytest.fixture
def clock():
    gc.clear_cache()
    c = FakeClock()
    with patch.object(gc, "_clock", c.now), patch.object(gc, "_sleep", c.sleep):
        yield c
    gc.clear_cache()


def _patch_http(seen, handler=None):
    h = handler or (lambda r: httpx.Response(200, json=NOMI))
    return patch.object(gc.httpx, "Client", mock_client_factory(h, seen))


def test_ua_and_params(clock):
    seen = []
    with _patch_http(seen):
        res = gc.search("Chamonix")
    assert res == [{"display_name": "Chamonix-Mont-Blanc, Haute-Savoie", "lat": "45.92", "lon": "6.87"}]
    assert seen[0].headers["user-agent"].startswith("AlpineRoute/")
    assert seen[0].url.params["countrycodes"] == "fr,it,ch,at,de,si"
    assert seen[0].url.params["limit"] == "5"


def test_one_request_per_second(clock):
    seen = []
    times = []
    def h(r):
        times.append(clock.t)
        return httpx.Response(200, json=NOMI)
    with _patch_http(seen, h):
        gc.search("Chamonix")
        gc.search("Argentiere")
        gc.search("Courmayeur")
    assert len(seen) == 3
    assert all(b - a >= gc.MIN_INTERVAL_S for a, b in zip(times, times[1:]))


def test_cache_hit_no_second_call(clock):
    seen = []
    with _patch_http(seen):
        gc.search("Chamonix")
        gc.search("  chamonix ")
    assert len(seen) == 1
    assert clock.slept == []


def test_cache_bounded(clock):
    seen = []
    with _patch_http(seen), patch.object(gc, "CACHE_SIZE", 2):
        for q in ("aaa", "bbb", "ccc"):
            gc.search(q)
        gc.search("aaa")  # sorti du cache -> nouvel appel
    assert len(seen) == 4


def test_api_geocode(clock):
    from alpineroute.api.main import app
    seen = []
    with _patch_http(seen):
        r = TestClient(app, base_url="http://localhost").get("/v1/geocode", params={"q": "Chamonix"})
    assert r.status_code == 200
    assert r.json()["results"][0]["lat"] == "45.92"


def test_api_geocode_short_query(clock):
    from alpineroute.api.main import app
    r = TestClient(app, base_url="http://localhost").get("/v1/geocode", params={"q": "ab"})
    assert r.status_code == 422


def test_api_geocode_upstream_down(clock):
    from alpineroute.api.main import app
    with _patch_http([], lambda r: httpx.Response(503)):
        r = TestClient(app, base_url="http://localhost").get("/v1/geocode", params={"q": "Chamonix"})
    assert r.status_code == 502
    body = r.json()
    assert body["code"] == "geocode_unavailable"
    assert "nominatim" not in body["detail"].lower()
