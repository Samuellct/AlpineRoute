# empreinte du code de calcul : si elle bouge, la mesure du banc est perimee
# \r vire avant hachage, la copie windows est en crlf et la CI en lf

import hashlib
import os

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WATCHED = ["alpineroute/pipeline.py", "alpineroute/config.py", "alpineroute/routing",
           "alpineroute/cost", "alpineroute/dem", "alpineroute/alpine"]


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


def code_hash():
    h = hashlib.sha256()
    for rel in sorted(_files()):
        with open(os.path.join(BACKEND, rel), "rb") as f:
            h.update(rel.encode() + b"\0" + f.read().replace(b"\r", b"") + b"\0")
    return h.hexdigest()[:16]
