# file de calcul bornee : places, purge ttl, identifiants
import threading
import time

import pytest

from alpineroute.api.jobs import JobStore, BusyError


def _blocking(gate, running, peak, lock):
    def work(job_id):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        gate.wait(5)
        with lock:
            running[0] -= 1
    return work


def test_six_jobs_deux_en_calcul_septieme_refuse():
    store = JobStore(workers=2, queue=4, ttl_s=900)
    gate, lock = threading.Event(), threading.Lock()
    running, peak = [0], [0]
    ids = [store.submit(_blocking(gate, running, peak, lock)) for _ in range(6)]
    time.sleep(0.2)
    assert running[0] == 2           # 2 en calcul, 4 en attente
    with pytest.raises(BusyError):
        store.submit(_blocking(gate, running, peak, lock))
    gate.set()
    deadline = time.time() + 5
    while store.active and time.time() < deadline:
        time.sleep(0.02)
    assert store.active == 0
    assert peak[0] == 2
    assert len(set(ids)) == 6 and all(len(i) == 32 for i in ids)   # uuid4 complet, 128 bits
    store.shutdown()


def test_place_rendue_apres_erreur():
    store = JobStore(workers=1, queue=0, ttl_s=900)

    def boom(job_id):
        raise RuntimeError("x")
    store.submit(boom)
    deadline = time.time() + 5
    while store.active and time.time() < deadline:
        time.sleep(0.02)
    assert store.active == 0
    store.submit(lambda job_id: None)    # la place est revenue
    store.shutdown()


def test_purge_ttl():
    store = JobStore(workers=1, queue=0, ttl_s=900)
    jid = store.submit(lambda job_id: store.update(job_id, status="completed", result={"a": 1}))
    deadline = time.time() + 5
    while store.get(jid)["status"] != "completed" and time.time() < deadline:
        time.sleep(0.02)
    assert store.get(jid)["result"] == {"a": 1}
    assert store.purge(now=time.monotonic() + 100) == 0      # encore dans le ttl
    assert store.purge(now=time.monotonic() + 901) == 1
    assert store.get(jid) is None
    store.shutdown()


def test_job_en_cours_jamais_purge():
    store = JobStore(workers=1, queue=0, ttl_s=0)
    gate = threading.Event()
    jid = store.submit(lambda job_id: gate.wait(5))
    assert store.purge(now=time.monotonic() + 10_000) == 0
    assert store.get(jid)["status"] == "running"
    gate.set()
    store.shutdown()


def test_run_passe_par_la_meme_file():
    store = JobStore(workers=1, queue=0, ttl_s=900)
    gate = threading.Event()
    fut = store.run(gate.wait, 5)
    with pytest.raises(BusyError):
        store.submit(lambda job_id: None)
    gate.set()
    fut.result(5)
    deadline = time.time() + 5
    while store.active and time.time() < deadline:
        time.sleep(0.02)
    assert store.active == 0
    store.shutdown()
