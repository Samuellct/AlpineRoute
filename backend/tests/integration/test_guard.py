# API fermee : origine, Host, tailles, zones refusees a la saisie
import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from alpineroute.api import main
from alpineroute.db.crud import list_zones
from alpineroute.db.schema import init_db

RING = [[6.9, 45.9], [6.91, 45.9], [6.91, 45.91], [6.9, 45.91], [6.9, 45.9]]
ZONE = {"name": "z", "zone_type": "forbidden", "geojson": {"type": "Polygon", "coordinates": [RING]}}


@pytest.fixture
def client(tmp_db):
    init_db(tmp_db)
    with patch.object(main, "DB_PATH", tmp_db):
        yield TestClient(main.app, base_url="http://localhost", raise_server_exceptions=False)


@pytest.mark.parametrize("headers, status", [
    ({}, 201),
    ({"Origin": "http://localhost:3000"}, 201),
    ({"Origin": "http://127.0.0.1:5173"}, 201),
    ({"Origin": "https://evil.example"}, 403),
    ({"Origin": "null"}, 403),
    ({"Sec-Fetch-Site": "cross-site"}, 403),
    ({"Host": "evil.example"}, 400),
])
def test_who_may_write(client, headers, status):
    assert client.post("/v1/zones", json=ZONE, headers=headers).status_code == status


def test_simple_post_cannot_empty_the_cache(client):
    # text/plain : pas de preflight cors, la requete part quand meme
    with patch("alpineroute.cost.cache.invalidate_cache") as inv:
        r = client.post("/admin/invalidate-cache", headers={"Origin": "https://evil.example", "Content-Type": "text/plain"})
    assert r.status_code == 403 and not inv.called


def test_foreign_page_gets_no_cors_header(client):
    r = client.options("/v1/zones/1", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "DELETE"})
    assert "access-control-allow-origin" not in r.headers


def test_body_size(client):
    r = client.post("/v1/zones", json={**ZONE, "name": "x" * 5_000_000})
    assert r.status_code == 413 and r.json()["code"] == "body_too_large"
    # sans content-length
    r = client.post("/v1/zones", content=(b"x" * 100_000 for _ in range(20)), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def _with(geom):
    return {**ZONE, "geojson": geom}


@pytest.mark.parametrize("zone, word", [
    ({**ZONE, "cost_multiplier": 0}, "multiplicateur"),
    ({**ZONE, "cost_multiplier": -1}, "multiplicateur"),
    ({**ZONE, "cost_multiplier": 1e308}, "multiplicateur"),
    ({**ZONE, "name": "x" * 201}, "nom"),
    ({**ZONE, "zone_type": "lave"}, "type de zone"),
    (_with({"a": [0]}), "polygone"),
    (_with({"type": "Point", "coordinates": [6.9, 45.9]}), "polygone"),
    (_with({"type": "Polygon", "coordinates": []}), "illisibles"),
    (_with({"type": "Polygon", "coordinates": [[[6.9, "a"]]]}), "illisibles"),
    (_with({"type": "Polygon", "coordinates": [[p[::-1] for p in RING]]}), "inversées"),
    (_with({"type": "Polygon", "coordinates": [[[100, 10], [101, 10], [101, 11], [100, 10]]]}), "hors des Alpes"),
    (_with({"type": "Polygon", "coordinates": [[[6.9, 45.9], [6.91, 45.9]]]}), "illisible"),
    (_with({"type": "Polygon", "coordinates": [[[6.9, 45.9], [6.91, 45.9], [6.92, 45.9], [6.9, 45.9]]]}), "surface"),
    (_with({"type": "Polygon", "coordinates": [RING * 1001]}), "détaillée"),
])
def test_bad_zone_is_refused_with_a_reason(client, zone, word):
    r = client.post("/v1/zones", json=zone)
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], str) and word in r.json()["detail"]
    assert client.get("/v1/zones").json()["count"] == 0


@pytest.mark.parametrize("value", ["Infinity", "NaN"])
def test_not_a_number(client, value):
    raw = json.dumps({**ZONE, "cost_multiplier": 7}).replace("7}", value + "}").replace('": 7', f'": {value}')
    r = client.post("/v1/zones", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_drawn_feature_and_crossed_outline_are_stored_clean(client, tmp_db):
    feature = {"type": "Feature", "properties": {"mode": "polygon"}, "geometry": ZONE["geojson"]}
    assert client.post("/v1/zones", json=_with(feature)).status_code == 201
    bow = [RING[0], RING[2], RING[1], RING[3], RING[0]]
    assert client.post("/v1/zones", json=_with({"type": "Polygon", "coordinates": [bow]})).status_code == 201
    kinds = [z["geojson"]["type"] for z in list_zones(tmp_db)]
    assert sorted(kinds) == ["MultiPolygon", "Polygon"]


def test_update_follows_the_same_rules(client):
    zid = client.post("/v1/zones", json=ZONE).json()["id"]
    assert client.put(f"/v1/zones/{zid}", json={"cost_multiplier": 0}).status_code == 422
    assert client.put(f"/v1/zones/{zid}", json={"geojson": {"a": 1}}).status_code == 422
    assert client.put(f"/v1/zones/{zid}", json={"name": "autre"}).status_code == 200


@pytest.mark.parametrize("bbox", ["nan,nan,nan,nan", "-180,-89,180,89", "7,46,6,45"])
def test_glacier_bbox(client, bbox):
    assert client.get("/v1/glaciers", params={"bbox": bbox}).status_code == 400


def test_internal_errors_stay_inside(client):
    secret = RuntimeError("C:/chemin/secret.fgb")
    with patch.object(main, "load_glaciers", side_effect=secret), patch.object(main, "reload_index", side_effect=secret), \
            patch.object(main, "get_alpine_route", return_value={"gpx_path": "secret/x.gpx"}), \
            patch.object(main, "run_pipeline", side_effect=ValueError("secret")):
        body = {"start_lat": 45.9, "start_lon": 6.9, "end_lat": 45.91, "end_lon": 6.91}
        got = [client.get("/v1/glaciers", params={"bbox": "6,45,7,46"}), client.post("/admin/reload-index"),
               client.get("/v1/alpine-routes/1/gpx"), client.post("/v1/calculate", json=body)]
    assert [r.status_code for r in got] == [500, 500, 404, 400]
    assert all("secret" not in r.text for r in got)


def test_bad_request_is_one_sentence(client):
    r = client.post("/v1/jobs", json={"start_lat": 10, "start_lon": 6.9, "end_lat": 45.9, "end_lon": "a"})
    assert r.status_code == 422
    assert r.json() == {"code": "invalid_input", "detail": "Saisie refusée : latitude 10.0 hors plage [41.0, 50.0] ; valeur refusée (arrivée)."}
