# docs/cost-function.md contre config.py : chaque constante citee existe, avec la meme valeur
# usage : python backend/scripts/check_cost_doc.py   (stdlib seule, lance par la CI)

import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "backend"))
from alpineroute import config  # noqa: E402

DOC = os.path.join(ROOT, "docs", "cost-function.md")
NAME = r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+(?:\.\w+)?"
ROW = re.compile(rf"^\| `({NAME})` \| ([^|]+) \|", re.M)


def lookup(name):
    const, _, key = name.partition(".")
    value = getattr(config, const)
    if key:
        value = value[int(key) if key.isdigit() else key]
    return value


def same(text, value):
    """'0,5 ; 0,95' contre (0.5, 0.95) ; compare a la precision ecrite dans la doc."""
    got = [t.strip().replace(" ", "").replace(",", ".") for t in text.split(";")]
    want = list(value) if isinstance(value, (tuple, list)) else [value]
    return len(got) == len(want) and all(
        float(g) == (w if float(g) == w else round(w, len(g.partition(".")[2])) if w % 1 and "." in g else None)
        for g, w in zip(got, want))


def check(doc):
    errors = []
    for name in sorted(set(re.findall(rf"`({NAME})`", doc))):
        try:
            lookup(name)
        except (AttributeError, KeyError, TypeError):
            errors.append(f"{name} : absent de config.py")
    rows = ROW.findall(doc)
    for name, text in rows:
        try:
            value = lookup(name)
        except (AttributeError, KeyError, TypeError):
            continue
        try:
            ok = same(text, value)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            errors.append(f"{name} : {text.strip()} dans la doc, {value} dans config.py")
    return errors, len(rows)


if __name__ == "__main__":
    with open(DOC, encoding="utf-8") as f:
        problems, n = check(f.read())
    if not n:
        problems.append("aucune valeur trouvee, le format des tableaux a change ?")
    print("\n".join(problems) or f"doc du cout ok : {n} valeurs")
    sys.exit(1 if problems else 0)
