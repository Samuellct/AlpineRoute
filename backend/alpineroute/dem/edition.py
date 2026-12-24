# edition de donnees : dossier prepare sur le PC (backend/scripts/build_*.py), lu par le calcul
# <EDITION_DIR>/current.txt = nom de la version active, <EDITION_DIR>/<version>/manifest.json
# rien ici ne touche le reseau

import hashlib
import json
import os

from alpineroute.config import EDITION_DIR
from alpineroute.utils import DataNotFoundError, l93_to_wgs84

_cache = {"key": None, "dir": None, "manifest": None, "sig": None}


def _load():
    """Relit manifest.json seulement s'il a bouge. Pas d'edition -> tout a None."""
    try:
        with open(os.path.join(EDITION_DIR, "current.txt"), encoding="utf-8") as f:
            d = os.path.join(EDITION_DIR, f.read().strip())
        path = os.path.join(d, "manifest.json")
        key = (path, os.stat(path).st_mtime_ns)
    except OSError:
        return {"dir": None, "manifest": None, "sig": None}
    if _cache["key"] != key:
        with open(path, "rb") as f:
            raw = f.read()
        _cache.update(key=key, dir=d, manifest=json.loads(raw),
                      sig=hashlib.sha256(raw).hexdigest()[:12])
    return _cache


def component(name):
    """Bloc du manifeste (osm, mnt, glaciers...) ou None."""
    m = _load()["manifest"]
    return m.get(name) if m else None


def signature():
    # entre dans la cle du cache de cout
    return _load()["sig"] or ""


def file_path(rel):
    d = _load()["dir"]
    if d is None:
        raise DataNotFoundError(f"pas d'edition de donnees dans {EDITION_DIR}")
    p = os.path.join(d, rel)
    if not os.path.exists(p):
        raise DataNotFoundError(f"absent de l'edition: {rel}")
    return p


def covers(name, bbox_l93):
    """L'emprise du bloc contient-elle toute la bbox ?"""
    c = component(name)
    if c is None:
        return False
    w, s, e, n = c["bbox_wgs84"]
    corners = [l93_to_wgs84(bbox_l93[x], bbox_l93[y]) for x in ("xmin", "xmax") for y in ("ymin", "ymax")]
    return all(w <= lon <= e and s <= lat <= n for lon, lat in corners)


def read_vector(name, rel, bbox_l93):
    """Entites d'un fichier vecteur (L93) qui touchent la bbox. Leve si non couvert."""
    import geopandas as gpd
    if not covers(name, bbox_l93):
        raise DataNotFoundError(f"emprise hors de l'edition ({name})")
    b = bbox_l93
    return gpd.read_file(file_path(rel), bbox=(b["xmin"], b["ymin"], b["xmax"], b["ymax"]))
