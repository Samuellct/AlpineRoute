# contrat /v1 : fichier a jour, tout est decrit, aucun mot interdit, flux qui reprend, annulation
import json
import os
import re
import threading
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from alpineroute.api import main
from alpineroute.api.jobs import JobStore
from alpineroute.calc_scope import checkpoint
from alpineroute.db.schema import init_db
from scripts import export_openapi

BODY = {"start_lat": 45.9, "start_lon": 6.9, "end_lat": 45.91, "end_lon": 6.91, "save": False}


@pytest.fixture
def client(tmp_db):
    init_db(tmp_db)
    store = JobStore(workers=1, queue=1, ttl_s=900)
    with patch.object(main, "DB_PATH", tmp_db), patch.object(main, "jobs", store):
        yield TestClient(main.app, base_url="http://localhost", raise_server_exceptions=False)
    store.shutdown()


def _until(test, timeout=5):
    end = time.time() + timeout
    while not test():
        assert time.time() < end, "trop long"
        time.sleep(0.01)


def test_file_is_up_to_date():
    with open(export_openapi.PATH, encoding="utf-8") as f:
        assert f.read() == export_openapi.current(), "relancer backend/scripts/export_openapi.py"


def test_reference_lists_every_address():
    path = os.path.join(os.path.dirname(export_openapi.PATH), "api-reference.md")
    with open(path, encoding="utf-8") as f:
        told = re.findall(r"^### (GET|POST|PUT|DELETE) (/\S+)", f.read(), re.M)
    known = {(verb.upper(), p) for p, ops in main.app.openapi()["paths"].items() for verb in ops}
    assert len(told) == len(set(told))
    assert set(told) == known, set(told) ^ known


def test_every_success_is_described():
    doc = main.app.openapi()
    for path, ops in doc["paths"].items():
        assert path.startswith(("/v1/", "/admin/")) or path == "/health"
        for verb, op in ops.items():
            ok = [r for code, r in op["responses"].items() if code.startswith("2")]
            assert ok and all(r.get("content") for r in ok), f"{verb} {path}"
            for r in ok:
                assert r["content"].get("application/json", {"schema": 1})["schema"], f"{verb} {path}"
    assert {"JobState", "RouteResult", "Error"} <= set(doc["components"]["schemas"])


def test_no_promise_and_no_old_field():
    text = json.dumps(main.app.openapi())
    assert not re.search(r"optimal|reliable|confidence|anisotropic|tobler|[A-Z]:[/\\\\]|/app/", text, re.I)


@pytest.mark.parametrize("verb, path, status, code", [
    ("get", "/v1/rien", 404, "not_found"), ("get", "/v1/routes/999", 404, "route_not_found"),
    ("get", "/v1/zones/999", 404, "zone_not_found"), ("get", "/v1/jobs/x", 404, "job_not_found"),
    ("delete", "/v1/jobs/x", 404, "job_not_found"), ("get", "/v1/routes/abc", 422, "invalid_input"),
    ("patch", "/v1/zones", 405, "method_not_allowed"), ("get", "/v1/glaciers?bbox=1", 400, "invalid_bbox"),
])
def test_one_error_shape(client, verb, path, status, code):
    r = client.request(verb, path)
    assert r.status_code == status
    assert set(r.json()) == {"code", "detail"} and r.json()["code"] == code


def test_crash_says_nothing(client):
    with patch.object(main, "list_routes", side_effect=RuntimeError("C:/secret/base.db")):
        r = client.get("/v1/routes")
    assert r.status_code == 500 and r.json()["code"] == "internal_error" and "secret" not in r.text


def test_old_addresses_still_answer(client):
    assert client.get("/routes").json() == client.get("/v1/routes").json()
    with patch.object(main, "run_pipeline", lambda *a, **k: {"status": "ok"}):
        jid = client.post("/calculate-async", json=BODY).json()["job_id"]
        assert '"completed"' in client.get(f"/progress/{jid}").text


def _events(text):
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(x.split(": ", 1) for x in block.split("\n"))
        out.append((int(lines["id"]), json.loads(lines["data"])))
    return out


def test_cut_stream_resumes_without_loss(client):
    go = threading.Event()

    def slow(req, progress_callback=None, layers_out=None):
        progress_callback(40, "dem")
        go.wait(5)
        return {"status": "ok", "route": None}
    with patch.object(main, "run_pipeline", slow):
        jid = client.post("/v1/jobs", json=BODY).json()["job_id"]
        _until(lambda: main.jobs.get(jid)["progress"] == 40)
        state = client.get(f"/v1/jobs/{jid}").json()
        assert state["status"] == "running" and state["step"] == "dem" and "result" not in state
        go.set()
        # la suite arrive pendant la coupure ; le jeton passe par un en-tete, comme le ferait un client mobile
        headers = {"Last-Event-ID": str(state["seq"]), "Authorization": "Bearer x", "Accept-Encoding": "gzip"}
        r = client.get(f"/v1/jobs/{jid}/events", headers=headers)
        assert "content-encoding" not in r.headers
        got = _events(r.text)
        assert got[-1][1]["status"] == "completed" and got[-1][1]["result"]["job_id"] == jid
        assert all(n > state["seq"] for n, _ in got)
        # et la fin se relit, meme deja recue
        again = client.get(f"/v1/jobs/{jid}/events", headers={"Last-Event-ID": str(got[-1][0])})
        assert _events(again.text) == got[-1:]


def test_cancel_frees_the_slot(client):
    seen = []

    def endless(req, progress_callback=None, layers_out=None):
        seen.append(1)
        try:
            while True:
                try:
                    checkpoint()
                    time.sleep(0.01)
                except Exception:       # une couche optionnelle en panne n'avale pas l'arret
                    pass
        finally:
            seen.append(2)
    with patch.object(main, "run_pipeline", endless):
        a, b = (client.post("/v1/jobs", json=BODY).json()["job_id"] for _ in range(2))
        assert client.post("/v1/jobs", json=BODY).json()["code"] == "busy"
        assert client.get(f"/v1/jobs/{b}").json()["status"] == "queued"
        assert client.delete(f"/v1/jobs/{b}").json()["status"] == "cancelled"
        assert main.jobs.active == 1        # rendue tout de suite, le calcul n'avait pas commence
        _until(lambda: seen)
        assert client.delete(f"/v1/jobs/{a}").json()["status"] == "cancelled"
        _until(lambda: main.jobs.active == 0)
        assert seen == [1, 2]
        assert _events(client.get(f"/v1/jobs/{a}/events").text)[-1][1]["status"] == "cancelled"
        assert client.delete(f"/v1/jobs/{a}").json()["status"] == "cancelled"


def test_long_json_is_compressed(client):
    zone = {"name": "z", "zone_type": "custom", "geojson": {"type": "Polygon", "coordinates": [
        [[6.9, 45.9], [6.91, 45.9], [6.91, 45.91], [6.9, 45.91], [6.9, 45.9]]]}}
    for _ in range(10):
        client.post("/v1/zones", json=zone)
    assert client.get("/v1/zones", headers={"Accept-Encoding": "gzip"}).headers["content-encoding"] == "gzip"


def test_old_saved_route_speaks_the_new_words(client):
    from alpineroute.db.crud import save_route
    geo = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[6.8, 45.9, 1000], [6.9, 45.8, None]]},
           "properties": {"route_index": 0, "is_optimal": True, "distance_km": 1.0, "dplus_m": 1, "dminus_m": 1,
                          "time_tobler_h": 1.0, "n_points": 2}}
    rid = save_route(main.DB_PATH, {"start_lat": 45.9, "start_lon": 6.8, "end_lat": 45.8, "end_lon": 6.9, "geojson": json.dumps(geo)})
    r = client.get(f"/v1/routes/{rid}")
    assert r.status_code == 200, r.text
    assert r.json()["geojson"]["properties"]["rank"] == 1
    assert not re.search("optimal|tobler", r.text)
    assert os.sep + "Users" not in r.text
