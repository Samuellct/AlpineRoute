# ecriture de l'edition : manifeste, empreintes, bascule. Partage par les scripts build_*

import datetime as dt
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from alpineroute.config import EDITION_DIR  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def version_dir(version):
    d = os.path.join(EDITION_DIR, version)
    os.makedirs(d, exist_ok=True)
    return d


def load_manifest(version):
    p = os.path.join(version_dir(version), "manifest.json")
    if not os.path.exists(p):
        return {"version": version, "crs": "EPSG:2154"}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write_component(version, name, meta, files):
    """Met a jour un bloc du manifeste. files : chemins relatifs au dossier de version."""
    d = version_dir(version)
    m = load_manifest(version)
    m[name] = {**meta, "built": dt.datetime.now().isoformat(timespec="seconds"),
               "files": {rel: {"sha256": sha256(os.path.join(d, rel)),
                               "bytes": os.path.getsize(os.path.join(d, rel))} for rel in sorted(files)}}
    tmp = os.path.join(d, "manifest.json.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(d, "manifest.json"))


def verify(version):
    """Fichiers absents ou modifies par rapport au manifeste."""
    d, bad = version_dir(version), []
    for name, block in load_manifest(version).items():
        for rel, info in (block.get("files", {}) if isinstance(block, dict) else {}).items():
            p = os.path.join(d, rel)
            if not os.path.exists(p) or sha256(p) != info["sha256"]:
                bad.append(f"{name}: {rel}")
    return bad


def activate(version):
    """Bascule : current.txt remplace d'un bloc, et seulement si tout est conforme."""
    bad = verify(version)
    if bad:
        sys.exit("edition non conforme, pas de bascule :\n" + "\n".join(bad[:20]))
    tmp = os.path.join(EDITION_DIR, "current.txt.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(version + "\n")
    os.replace(tmp, os.path.join(EDITION_DIR, "current.txt"))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("verify", "activate"):
        sys.exit("usage: _edition.py verify|activate <version>")
    if sys.argv[1] == "activate":
        activate(sys.argv[2])
        print("active :", sys.argv[2])
    else:
        bad = verify(sys.argv[2])
        print("\n".join(bad) or "conforme")
        sys.exit(1 if bad else 0)
