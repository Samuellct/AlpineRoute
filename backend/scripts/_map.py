# fichiers de la carte affichee : <edition>/<version>/map/, avec leur propre manifeste
# a part de celui du calcul : changer le fond ne perime ni le cache de cout ni la mesure du banc

import datetime as dt
import json
import os

import _edition

# meme emprise que les sentiers de l'edition (build_osm.py) : ouest, sud, est, nord
BBOX = (5.3, 43.6, 8.0, 46.6)


def map_dir(version):
    d = os.path.join(_edition.version_dir(version), "map")
    os.makedirs(d, exist_ok=True)
    return d


def write_block(version, name, meta):
    """Note un fichier de la carte. Le manifeste est remplace d'un bloc."""
    d = map_dir(version)
    p = os.path.join(d, "manifest.json")
    m = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
    path = os.path.join(d, f"{name}.pmtiles")
    m[name] = {**meta, "bytes": os.path.getsize(path), "sha256": _edition.sha256(path),
               "built": dt.datetime.now().isoformat(timespec="seconds")}
    with open(p + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f, ensure_ascii=False, indent=1)
    os.replace(p + ".tmp", p)
