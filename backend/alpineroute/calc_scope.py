# ce qui ne vit que le temps d'un calcul : reponses du moteur deja recues, fichiers de relief ouverts
# propre a un fil et a un calcul : un fichier rasterio partage entre fils rend des altitudes fausses sans erreur
# et l'arret demande : verifie a chaque lecture de relief, appel au moteur et point de progression

import os
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar

# fichiers gardes ouverts : leurs blocs aussi. GDAL prend sinon 5 % de la memoire du PC (Mo)
os.environ.setdefault("GDAL_CACHEMAX", "96")

import rasterio  # noqa: E402

MAX_OPEN = 400      # une zone de 30 km a 1 m en demande 900 : au-dela, le moins recent est ferme

_current = ContextVar("calc_scope", default=None)
_stopped = ContextVar("calc_stopped", default=None)     # () -> bool, pose par la file de calcul


class Cancelled(BaseException):
    """Calcul annule. Pas une Exception : une couche optionnelle avalerait l'arret comme une panne."""


def checkpoint():
    stopped = _stopped.get()
    if stopped is not None and stopped():
        raise Cancelled


@contextmanager
def stop_when(stopped):
    token = _stopped.set(stopped)
    try:
        yield
    finally:
        _stopped.reset(token)


class CalcScope:
    def __init__(self, max_open=MAX_OPEN):
        self.answers = {}
        self.max_open = max_open
        self._files = OrderedDict()

    def dataset(self, path):
        ds = self._files.get(path)
        if ds is None:
            if len(self._files) >= self.max_open:
                self._files.popitem(last=False)[1].close()
            ds = self._files[path] = rasterio.open(path)
        self._files.move_to_end(path)
        return ds

    def close(self):
        while self._files:
            self._files.popitem()[1].close()


def current():
    """Le calcul en cours dans ce fil, None hors d'un calcul."""
    return _current.get()


@contextmanager
def calc_scope():
    scope = CalcScope()
    token = _current.set(scope)
    try:
        yield scope
    finally:
        _current.reset(token)
        scope.close()


@contextmanager
def open_raster(path):
    """Fichier de relief : garde ouvert jusqu'a la fin du calcul, ou ferme aussitot hors d'un calcul."""
    checkpoint()
    scope = current()
    if scope is None:
        with rasterio.open(path) as ds:
            yield ds
    else:
        yield scope.dataset(path)
