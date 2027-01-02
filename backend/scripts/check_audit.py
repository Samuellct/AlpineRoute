# la sortie json de pip-audit contient-elle vraiment l'environnement ?
#   python backend/scripts/check_audit.py audit.json

import json
import os
import sys

MIN_PACKAGES = 50       # l'environnement complet en a plus de 100


def main(path):
    found = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            found = [d for d in json.load(f)["dependencies"] if "version" in d]
    for d in found:
        for v in d["vulns"]:
            print(f"{d['name']} {d['version']} : {v['id']}, corrige en {', '.join(v['fix_versions']) or '?'}")
    print(f"{len(found)} paquets examines")
    if len(found) < MIN_PACKAGES:
        print(f"::error::moins de {MIN_PACKAGES} paquets : l'audit n'a pas lu l'environnement")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
