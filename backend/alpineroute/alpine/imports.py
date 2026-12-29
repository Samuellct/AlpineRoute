# controle d'une trace a l'import : ce qu'elle doit dire d'elle-meme, et ce qui la fait refuser

import re

from alpineroute.alpine.grades import GRADE_ORDINAL
from alpineroute.config import TRAIL_COST_RANGE

ORIGINS = ("recorded", "drawn")
FIELDS = {"activity": "activité", "season": "saison", "grade": "cotation", "origin": "origine"}

_IMPORT_TEXT = {
    "unreadable": "Index des traces illisible.",
    "entry": "Entrée {n} refusée : type ou fichier absent ou inconnu.",
    "missing": "{file} : refusée, champ manquant ({fields}).",
    "ski": "{file} : refusée, trace de ski. Le calcul se fait à pied.",
    "winter": "{file} : refusée, trace d'hiver. Le calcul suppose un terrain sans neige.",
    "value": "{file} : refusée, valeur inconnue ({fields}).",
    "file": "{file} : refusée, fichier GPX absent, vide ou illisible.",
    "cut": "{file} : trace coupée en {n} morceaux, il manque des points entre eux.",
    "loose": "{file} : extrémité à {m} m de {other}, pas raccordée. Il faut {limit} m au plus.",
    "cost": "{file} : poids {value} ramené à {used} (bornes {low} à {high}).",
}


def message(code, **values):
    return {"file": values.get("file"), "code": code, "refused": code not in ("cut", "loose", "cost"),
            "message": _IMPORT_TEXT[code].format(**values)}


def known_grade(entry):
    """T1 a T6, cotation alpine, ou K1 a K6 pour une via ferrata."""
    g = str(entry["grade"])
    if re.fullmatch(r"K[1-6]", g):
        return entry.get("segment_type") == "via_ferrata"
    return g in GRADE_ORDINAL or bool(re.fullmatch(r"T[1-6][+-]?", g))


def refusal(entry):
    """Message de refus d'une entree d'index, None si elle est bonne."""
    f = entry["gpx_file"]
    if entry.get("activity") == "ski":
        return message("ski", file=f)
    if entry.get("season") == "winter":
        return message("winter", file=f)
    lack = [name for k, name in FIELDS.items() if not str(entry.get(k) or "").strip()]
    if lack:
        return message("missing", file=f, fields=", ".join(lack))
    good = {"activity": entry["activity"] in ("hiking", "alpinism"), "season": entry["season"] == "summer",
            "grade": known_grade(entry), "origin": entry["origin"] in ORIGINS}
    bad = [FIELDS[k] for k, ok in good.items() if not ok]
    return message("value", file=f, fields=", ".join(bad)) if bad else None


def cost_note(entry):
    """Un poids hors des bornes ne sert pas tel quel, autant le dire."""
    low, high = TRAIL_COST_RANGE
    v = entry.get("trail_cost")
    if v is None or low <= v <= high:
        return None
    shown = dict(value=v, used=min(max(v, low), high), low=low, high=high)
    return message("cost", file=entry["gpx_file"], **{k: str(x).replace(".", ",") for k, x in shown.items()})
