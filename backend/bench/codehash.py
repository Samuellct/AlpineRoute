# empreintes de la mesure : code, edition, tuiles, bibliotheque GPX, segments en base.
# si l'une bouge, la mesure du banc est perimee
# \r vire avant hachage, la copie windows est en crlf et la CI en lf

import hashlib
import json
import os
import sqlite3
import urllib.request

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_VALHALLA = "http://127.0.0.1:8012"      # localhost essaie ::1 d'abord sous windows : 2 s de plus par appel
GPX_DIR = os.path.join(os.path.dirname(BACKEND), "data", "gpx")
WATCHED = ["alpineroute/pipeline.py", "alpineroute/stages", "alpineroute/config.py", "alpineroute/utils.py", "alpineroute/http_client.py", "alpineroute/calc_scope.py",
           "alpineroute/api/models.py", "alpineroute/db/crud.py", "alpineroute/db/schema.py",
           "alpineroute/routing", "alpineroute/cost", "alpineroute/dem", "alpineroute/alpine",
           # ce qui mesure ; le juge et la lecture des resultats n'y sont pas
           "bench/run_refset.py", "bench/metrics.py", "bench/criteria.py", "bench/geo.py", "bench/witnesses.py",
           "bench/refset/couples.json", "bench/refset/witnesses.json"]


def _files():
    for w in WATCHED:
        p = os.path.join(BACKEND, w)
        if os.path.isfile(p):
            yield w
            continue
        for root, _, names in os.walk(p):
            for n in names:
                if n.endswith(".py"):
                    yield os.path.relpath(os.path.join(root, n), BACKEND).replace(os.sep, "/")


def _digest(root, names):
    h = hashlib.sha256()
    for rel in sorted(names):
        with open(os.path.join(root, rel), "rb") as f:
            h.update(rel.encode() + b"\0" + f.read().replace(b"\r", b"") + b"\0")
    return h.hexdigest()[:16]


def code_hash():
    return _digest(BACKEND, _files())


def library_hash(root=None):
    """Traces GPX livrees et leur index. La licence n'y change rien."""
    root = root or GPX_DIR
    return _digest(root, [os.path.relpath(os.path.join(d, n), root).replace(os.sep, "/")
                          for d, _, names in os.walk(root) for n in names if n.endswith((".gpx", ".json"))])


def segments_hash(db_path):
    """Segments de la base, sans leur date de creation. None sans base."""
    if not os.path.exists(db_path):
        return None
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT gpx_path, segment_type, trail_cost, start_lat, start_lon, end_lat, end_lon "
                            "FROM terrain_segments ORDER BY gpx_path").fetchall()
    except sqlite3.OperationalError:
        return None
    finally:
        conn.close()
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16] if rows else None


def tiles_id(url):
    """Version du moteur et date des tuiles, None s'il ne repond pas."""
    try:
        with urllib.request.urlopen(url + "/status", timeout=3) as r:
            s = json.load(r)
        return f"{s['version']}/{s['tileset_last_modified']}"
    except (OSError, ValueError, KeyError):
        return None


def data_ids(url, db_path):
    from alpineroute.dem.edition import signature
    return dict(edition=signature() or None, tiles=tiles_id(url), library=library_hash(), segments=segments_hash(db_path))


def stale(meta):
    """Pourquoi la mesure ne vaut plus ici. Ce qui n'est pas lisible (CI : ni edition ni tuiles) est ignore."""
    from alpineroute.config import DB_PATH
    out = [] if meta.get("code_hash") == code_hash() else ["code"]
    # le moteur de l'app n'est pas celui du banc : sans adresse explicite, celle du banc
    now = data_ids(os.environ.get("ALPINEROUTE_VALHALLA_URL", BENCH_VALHALLA), DB_PATH)
    return out + [k for k, v in now.items() if v is not None and v != (meta.get("data") or {}).get(k)]
