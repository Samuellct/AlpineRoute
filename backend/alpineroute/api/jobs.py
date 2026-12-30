# file de calculs bornee, en processus : W calculs en parallele, Q en attente, 429 au-dela
# les jobs finis sont purges apres ttl_s (resultat + calques avec)

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from alpineroute.calc_scope import Cancelled, stop_when

FINISHED = ("completed", "error", "cancelled")


class BusyError(Exception):
    code = "busy"


class JobStore:
    def __init__(self, workers, queue, ttl_s):
        self.workers = workers
        self.slots = workers + queue
        self.ttl_s = ttl_s
        self._pool = None       # cree au premier calcul, recree apres shutdown (relance de l'app)
        self._lock = threading.Lock()
        self._jobs = {}
        self._futures = {}
        self._active = 0        # en calcul + en attente

    def _executor(self):
        with self._lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="calc")
            return self._pool

    # -- places dans la file --

    def _take_slot(self):
        with self._lock:
            if self._active >= self.slots:
                raise BusyError("file de calcul pleine")
            self._active += 1

    def _free_slot(self):
        with self._lock:
            self._active -= 1

    @property
    def active(self):
        with self._lock:
            return self._active

    def run(self, fn, *args):
        """Calcul sans job (POST /calculate) : passe par la meme file. -> Future"""
        self._take_slot()
        try:
            fut = self._executor().submit(fn, *args)
        except BaseException:
            self._free_slot()
            raise
        fut.add_done_callback(lambda _: self._free_slot())
        return fut

    # -- jobs suivis --

    def submit(self, work):
        """work(job_id) tourne dans le pool et met le job a jour via update(). -> job_id (128 bits)"""
        self.purge()
        job_id = uuid.uuid4().hex
        self._take_slot()
        with self._lock:
            self._jobs[job_id] = {"status": "queued", "progress": 0, "step": "init", "message": "Démarrage...",
                                  "finished_at": None, "seq": 1}

        def _run():
            self.update(job_id, status="running")
            try:
                with stop_when(lambda: self.cancelled(job_id)):
                    work(job_id)
            except Cancelled:
                pass
            finally:
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job is not None and job["finished_at"] is None:
                        job["finished_at"] = time.monotonic()

        def _done(_):
            # calcul fini, ou retire de la file avant d'avoir commence : la place revient dans les deux cas
            with self._lock:
                self._futures.pop(job_id, None)
            self._free_slot()

        try:
            fut = self._executor().submit(_run)
        except BaseException:
            with self._lock:
                self._jobs.pop(job_id, None)
            self._free_slot()
            raise
        with self._lock:
            self._futures[job_id] = fut
        fut.add_done_callback(_done)
        return job_id

    def update(self, job_id, **fields):
        """Sans effet sur un job fini ou annule."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] in FINISHED:
                return
            job.update(fields, seq=job["seq"] + 1)      # numero du message, pour reprendre le flux
            if fields.get("status") in FINISHED:
                job["finished_at"] = time.monotonic()

    def cancel(self, job_id):
        """Annule un job en attente ou en cours ; un job fini ne bouge plus. -> copie du job, None si inconnu"""
        self.update(job_id, status="cancelled", message="Calcul annulé")
        with self._lock:
            fut = self._futures.get(job_id)
        if fut is not None:
            fut.cancel()        # en cours : sans effet, le calcul s'arrete au prochain checkpoint
        return self.get(job_id)

    def cancelled(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            return job is None or job["status"] == "cancelled"

    def get(self, job_id):
        """Copie du job (lecture coherente pour le SSE), None si inconnu ou purge."""
        self.purge()
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def purge(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            old = [k for k, j in self._jobs.items()
                   if j["finished_at"] is not None and now - j["finished_at"] > self.ttl_s]
            for k in old:
                del self._jobs[k]
        return len(old)

    def __len__(self):
        with self._lock:
            return len(self._jobs)

    def clear(self):
        with self._lock:
            self._jobs.clear()

    def shutdown(self):
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
