# recherche de lieu via nominatim, cote serveur
# politique osm : 1 req/s max pour toute l'appli + UA identifiable, d'ou le verrou global et le cache

import threading
import time
from collections import OrderedDict

import httpx

from alpineroute.http_client import HEADERS
from alpineroute.utils import DownloadError

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_COUNTRIES = "fr,it,ch,at,de,si"
NOMINATIM_LIMIT = 5
MIN_INTERVAL_S = 1.0
CACHE_SIZE = 128

_lock = threading.Lock()
_last_call = float("-inf")
_cache: "OrderedDict[str, list]" = OrderedDict()

# remplacables dans les tests
_clock = time.monotonic
_sleep = time.sleep


def _key(q):
    return " ".join(q.lower().split())


def search(q):
    """liste de lieux {display_name, lat, lon} pour la requete q (cache LRU)."""
    global _last_call
    key = _key(q)

    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]

        wait = _last_call + MIN_INTERVAL_S - _clock()
        if wait > 0:
            _sleep(wait)
        _last_call = _clock()

        params = {"q": q, "format": "json", "limit": NOMINATIM_LIMIT, "countrycodes": NOMINATIM_COUNTRIES}
        try:
            with httpx.Client(headers=HEADERS, timeout=10) as client:
                resp = client.get(NOMINATIM_URL, params=params)
                resp.raise_for_status()
                raw = resp.json()
        except (httpx.HTTPError, ValueError) as e:
            raise DownloadError(f"nominatim: {e}", code="geocode_unavailable") from e

        # on ne renvoie que ce que le front affiche
        results = [
            {"display_name": r.get("display_name", ""), "lat": r.get("lat"), "lon": r.get("lon")}
            for r in raw if r.get("lat") is not None and r.get("lon") is not None
        ]
        _cache[key] = results
        if len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
        return results


def clear_cache():
    global _last_call
    with _lock:
        _cache.clear()
        _last_call = float("-inf")
