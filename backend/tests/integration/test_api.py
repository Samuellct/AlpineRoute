# tests API FastAPI (TestClient)
import json
import threading
import time

import numpy as np
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

from alpineroute.api import main
from alpineroute.api.jobs import JobStore
from alpineroute.api.main import app
from alpineroute.db.schema import init_db


@pytest.fixture
def client(tmp_db):
    """TestClient avec DB temporaire."""
    with patch("alpineroute.api.main.DB_PATH", tmp_db), \
         patch("alpineroute.api.main.init_db", lambda: init_db(tmp_db)), \
         patch("alpineroute.api.main.valhalla_available", return_value=False), \
         patch("alpineroute.api.main.reload_index", return_value={"routes": 0, "segments": 0, "skipped": 0}):
        with TestClient(app, base_url="http://localhost") as c:
            yield c


class TestHealth:
    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


class TestRoutes:
    def test_routes_empty(self, client):
        r = client.get("/v1/routes")
        assert r.status_code == 200
        data = r.json()
        assert data["count"] == 0
        assert data["routes"] == []


class TestGlaciers:
    def test_glaciers_bad_bbox(self, client):
        r = client.get("/v1/glaciers?bbox=invalid")
        assert r.status_code == 400

    def test_glaciers_incomplete_bbox(self, client):
        r = client.get("/v1/glaciers?bbox=1,2,3")
        assert r.status_code == 400


_REQ = {"start_lat": 45.9, "start_lon": 6.9, "end_lat": 45.91, "end_lon": 6.91, "save": False}
_BBOX = {"lat_min": 45.9, "lat_max": 45.91, "lon_min": 6.9, "lon_max": 6.91}


def _wait(client, job_id, timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = main.jobs.get(job_id)
        if job and job["status"] in ("completed", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("job pas fini")


class TestJobs:
    def test_layer_unknown_job_404(self, client):
        assert client.get("/v1/jobs/abc/layers/cost").status_code == 404

    def test_old_global_endpoints_gone(self, client):
        assert client.get("/cost-surface").status_code == 404
        assert client.get("/altitude-surface").status_code == 404

    def test_each_job_serves_its_own_layers(self, client):
        # 2 calculs : chacun ses calques, jamais ceux de l'autre
        calls = []

        def fake(req, progress_callback=None, layers_out=None):
            k = len(calls)
            calls.append(k)
            grid = np.full((20, 30), 1.0 + k, dtype=np.float32)
            grid[:, : 10 * (k + 1)] = 50.0       # motif different par calcul
            layers_out["cost"] = (grid, _BBOX)
            layers_out["altitude"] = (np.full((20, 30), 1000.0 + 500 * k) + np.arange(30), _BBOX)
            return {"status": "ok", "route": {"geometry": {"coordinates": [[0, 0], [1, 1]]},
                                               "properties": {"distance_km": 1}}}

        with patch.object(main, "DEV_LAYERS", True), patch.object(main, "run_pipeline", fake):
            a = client.post("/v1/jobs", json=_REQ).json()["job_id"]
            ja = _wait(client, a)
            b = client.post("/v1/jobs", json=_REQ).json()["job_id"]
            jb = _wait(client, b)
            assert len(a) == 32 and a != b
            assert ja["result"]["dev_layers"] == ["altitude", "cost"]
            assert ja["result"]["job_id"] == a
            pa = client.get(f"/v1/jobs/{a}/layers/cost")
            pb = client.get(f"/v1/jobs/{b}/layers/cost")
            assert pa.status_code == pb.status_code == 200
            assert pa.headers["content-type"] == "image/png"
            assert pa.content != pb.content
            assert pa.content == ja["layers"]["cost"]["png"]
            assert pb.content == jb["layers"]["cost"]["png"]
            assert client.get(f"/v1/jobs/{b}/layers/altitude").status_code == 200

    def test_no_layers_without_dev_mode(self, client):
        def fake(req, progress_callback=None, layers_out=None):
            assert layers_out is None
            return {"status": "ok", "route": None}
        with patch.object(main, "DEV_LAYERS", False), patch.object(main, "run_pipeline", fake):
            a = client.post("/v1/jobs", json=_REQ).json()["job_id"]
            job = _wait(client, a)
            assert "dev_layers" not in job["result"]
            assert client.get(f"/v1/jobs/{a}/layers/cost").status_code == 404

    def test_queue_full_429(self, client):
        gate = threading.Event()

        def slow(req, progress_callback=None, layers_out=None):
            gate.wait(5)
            return {"status": "ok"}

        store = JobStore(workers=2, queue=4, ttl_s=900)
        try:
            with patch.object(main, "jobs", store), patch.object(main, "run_pipeline", slow):
                codes = [client.post("/v1/jobs", json=_REQ).status_code for _ in range(6)]
                assert codes == [202] * 6
                r = client.post("/v1/jobs", json=_REQ)
                assert r.status_code == 429
                assert r.json()["code"] == "busy"
                r = client.post("/v1/calculate", json=_REQ)
                assert r.status_code == 429
                gate.set()
        finally:
            gate.set()
            store.shutdown()


class TestZonesCRUD:
    def _create_zone(self, client, name="test_zone"):
        payload = {
            "name": name,
            "zone_type": "crevasse",
            "cost_multiplier": 100.0,
            "geojson": {
                "type": "Polygon",
                "coordinates": [[[6.8, 45.8], [6.9, 45.8],
                                  [6.9, 45.9], [6.8, 45.9], [6.8, 45.8]]]
            },
            "active": True,
        }
        return client.post("/v1/zones", json=payload)

    def test_create_zone(self, client):
        r = self._create_zone(client)
        assert r.status_code == 201
        assert r.json()["status"] == "created"

    def test_list_zones(self, client):
        self._create_zone(client, "zone_a")
        self._create_zone(client, "zone_b")
        r = client.get("/v1/zones")
        assert r.status_code == 200
        assert r.json()["count"] == 2

    def test_get_zone(self, client):
        cr = self._create_zone(client)
        zone_id = cr.json()["id"]
        r = client.get(f"/v1/zones/{zone_id}")
        assert r.status_code == 200
        assert r.json()["name"] == "test_zone"

    def test_update_zone(self, client):
        cr = self._create_zone(client)
        zone_id = cr.json()["id"]
        r = client.put(f"/v1/zones/{zone_id}", json={"name": "renamed"})
        assert r.status_code == 200
        # verif
        r2 = client.get(f"/v1/zones/{zone_id}")
        assert r2.json()["name"] == "renamed"

    def test_delete_zone(self, client):
        cr = self._create_zone(client)
        zone_id = cr.json()["id"]
        r = client.delete(f"/v1/zones/{zone_id}")
        assert r.status_code == 200
        # verif supprimee
        r2 = client.get(f"/v1/zones/{zone_id}")
        assert r2.status_code == 404

    def test_delete_zone_not_found(self, client):
        r = client.delete("/v1/zones/9999")
        assert r.status_code == 404


class TestTerrainSegments:
    def test_list_empty(self, client):
        r = client.get("/v1/terrain-segments")
        assert r.status_code == 200
        data = r.json()
        assert data["count"] == 0
        assert data["segments"] == []

    def test_geojson_empty(self, client):
        r = client.get("/v1/terrain-segments/geojson")
        assert r.status_code == 200
        data = r.json()
        assert data["type"] == "FeatureCollection"
        assert data["features"] == []


class TestAlpineRoutes:
    def test_list_empty(self, client):
        r = client.get("/v1/alpine-routes")
        assert r.status_code == 200
        assert r.json()["count"] == 0

    def test_summits_empty(self, client):
        r = client.get("/v1/alpine-routes/summits")
        assert r.status_code == 200
        assert r.json()["count"] == 0

    def test_geojson_empty(self, client):
        r = client.get("/v1/alpine-routes/geojson")
        assert r.status_code == 200
        data = r.json()
        assert data["type"] == "FeatureCollection"
        assert data["features"] == []

    def test_get_nonexistent(self, client):
        r = client.get("/v1/alpine-routes/9999")
        assert r.status_code == 404

    def test_reload_index(self, client):
        r = client.post("/admin/reload-index")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_gpx_says_out_of_profile_and_keeps_warnings(client):
    import gpxpy
    from alpineroute.db.crud import save_route
    geo = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[6.8, 45.9, 1000], [6.9, 45.8, 1100]]},
           "properties": {"distance_km": 1.0, "dplus_m": 100, "dminus_m": 0, "n_points": 2, "out_of_profile": [{"reason": "glacier", "km": 1.2}, {"reason": "zone", "km": 0.1}]}}
    rid = save_route(main.DB_PATH, {"name": "A & B", "start_lat": 45.9, "start_lon": 6.8, "end_lat": 45.8, "end_lon": 6.9,
                                    "geojson": json.dumps(geo), "distance_m": 1000, "dplus_m": 100,
                                    "warnings": [{"code": "snow_possible", "message": "Terrain supposé sans neige."},
                                                 {"code": "out_of_profile_alternative", "message": "autre trace"}]})
    assert client.get(f"/v1/routes/{rid}").json()["warnings"][0]["code"] == "snow_possible"
    gpx = gpxpy.parse(client.get(f"/v1/routes/{rid}/gpx").text)
    assert gpx.tracks[0].name == "HORS PROFIL - A & B"
    for text in (gpx.description, gpx.tracks[0].description):
        assert "HORS PROFIL : glacier, zone interdite." in text and "sans neige" in text
        assert "autre trace" not in text
        assert "OpenStreetMap (ODbL)" in text
    assert "odbl" in gpx.copyright_license


def test_unsaved_route_is_exported(client):
    route = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[6.8, 45.9, 1000], [6.9, 45.8, None]]},
             "properties": {"rank": 1, "distance_km": 1.0, "dplus_m": 1, "dminus_m": 1, "n_points": 2}}
    r = client.post("/v1/export/gpx", json={"route": route, "name": "essai", "stale": True})
    assert r.status_code == 200 and "Réglages modifiés" in r.text and r.headers["content-type"] == "application/gpx+xml"
    assert client.post("/v1/export/gpx", json={"route": {}, "name": "essai"}).json()["code"] == "invalid_input"
