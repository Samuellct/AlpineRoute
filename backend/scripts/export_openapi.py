# ecrit docs/openapi.json ; --check echoue si le fichier n'est plus celui du code
#   conda run -n alpineroute python scripts/export_openapi.py [--check]

import json
import os
import sys

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(os.path.dirname(BACKEND), "docs", "openapi.json")
sys.path.insert(0, BACKEND)


def current():
    from alpineroute.api.main import app
    return json.dumps(app.openapi(), ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def main():
    text = current()
    if "--check" in sys.argv:
        with open(PATH, encoding="utf-8") as f:
            if f.read() != text:
                sys.exit("docs/openapi.json ne correspond plus a l'API : relancer scripts/export_openapi.py")
        return
    with open(PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


if __name__ == "__main__":
    main()
