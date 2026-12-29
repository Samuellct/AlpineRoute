# appels HTTP vers Valhalla : un seul endroit pour la reprise et l'etat du service

import logging
import time

import httpx

from alpineroute.config import (
    VALHALLA_BASE_URL, VALHALLA_TIMEOUT_S, VALHALLA_RETRY_DELAYS_S, VALHALLA_STATE_TTL_S,
)
from alpineroute.http_client import HEADERS

log = logging.getLogger(__name__)

# coupure ou redemarrage : on retente. Un read timeout non (requete trop lourde, elle le resterait)
_CUT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.WriteError,
        httpx.RemoteProtocolError)
_RETRY_STATUS = (502, 503, 504)

_state = {"up": None, "t": 0.0, "tiles": None}


def _mark(up):
    _state.update(up=up, t=time.monotonic())


def _fresh(up):
    return _state["up"] is up and time.monotonic() - _state["t"] < VALHALLA_STATE_TTL_S


def _request(send, retry):
    """Envoie, avec reprise bornee si retry. Leve httpx.HTTPError si la coupure dure."""
    delays = VALHALLA_RETRY_DELAYS_S if retry else ()
    for i in range(len(delays) + 1):
        try:
            r = send()
            if r.status_code not in _RETRY_STATUS or i == len(delays):
                return r
            why = f"HTTP {r.status_code}"
        except _CUT as e:
            if i == len(delays):
                _mark(False)   # les appels suivants n'attendent pas chacun leur tour
                raise
            why = type(e).__name__
        log.warning("valhalla: %s, nouvel essai dans %ss (%d/%d)", why, delays[i], i + 1, len(delays))
        time.sleep(delays[i])


def post(path, payload):
    r = _request(lambda: httpx.post(f"{VALHALLA_BASE_URL}{path}", json=payload, headers=HEADERS,
                                    timeout=VALHALLA_TIMEOUT_S), retry=not _fresh(False))
    if r.status_code == 200:
        _mark(True)
    return r


def available():
    """Valhalla repond ? Ne leve jamais. Reponse gardee VALHALLA_STATE_TTL_S.
    Jamais vu debout = pas d'attente (installation sans conteneur)."""
    if _fresh(True) or _fresh(False):
        return _state["up"]
    try:
        r = _request(lambda: httpx.get(f"{VALHALLA_BASE_URL}/status", headers=HEADERS, timeout=5),
                     retry=_state["up"] is True)
        up = r.status_code == 200
        if up:
            _state["tiles"] = _tiles_date(r)
    except (httpx.HTTPError, OSError):
        up = False
    _mark(up)
    return up


def _tiles_date(response):
    try:
        return response.json().get("tileset_last_modified")
    except (ValueError, AttributeError):
        return None


def tiles_date():
    """Date des tuiles au dernier /status, None si inconnue."""
    return _state["tiles"]


def reset_state():
    _state.update(up=None, t=0.0, tiles=None)
