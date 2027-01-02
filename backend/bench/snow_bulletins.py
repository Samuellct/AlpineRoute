# regle de neige d'hiver, abaissee d'apres la limite d'enneigement des bulletins de Meteo-France (massif du Mont-Blanc)
#   python -m bench.snow_bulletins fetch    # archive publique, Licence Ouverte 2.0, 4 min, reprend ou il s'etait arrete
#   python -m bench.snow_bulletins fit      # seuils -> results/snow_bulletins.json
# les sorties datees placent la neige trop haut en hiver : elles sont surtout a ski et n'en disent que le point haut

import json
import os
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

from bench import snow

HOST = "https://files.data.gouv.fr"
ARCHIVE = HOST + "/meteofrance/data/BULLETIN/BRA/"
YEARS = range(2020, 2027)
MONTHS = (11, 12, 1, 2, 3, 4, 5)        # pas de bulletin regulier en dehors
DAYS = (8, 22)
QUARTER = 25            # choix d'auteur : premier quart des limites en versant nord
PATH = snow._path("bulletins.json")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _get(url):
    time.sleep(1.2)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=40) as r:
            return r.read()
    except OSError as e:
        print(url, e, flush=True)
        return b""


def fetch():
    """[annee, mois, jour, limite sud, limite nord, niveaux] de deux bulletins par mois."""
    rows = []
    if os.path.exists(PATH):
        with open(PATH, encoding="utf-8") as f:
            rows = json.load(f)
    known = {tuple(r[:3]) for r in rows}
    for y, m, d in ((y, m, d) for y in YEARS for m in MONTHS for d in DAYS if (y, m, d) not in known):
        page = _get(f"{ARCHIVE}{y}/{m:02d}/{d:02d}/xml/").decode(errors="replace")
        link = re.search(r'href="(/meteofrance[^"]*/mont-blanc_[^"]+\.xml)"', page, re.I)
        if not link:
            continue
        try:
            e = ET.fromstring(_get(HOST + link[1])).find(".//ENNEIGEMENT")
        except ET.ParseError:
            continue
        if e is not None:
            rows.append([y, m, d, e.get("LimiteSud"), e.get("LimiteNord"),
                         {v.get("ALTI"): (v.get("N"), v.get("S")) for v in e.findall("NIVEAU")}])
            with open(PATH, "w", encoding="utf-8") as f:
                json.dump(rows, f)
    print(len(rows), "bulletins")


def north(rows):
    """(annee, mois, limite nord) des bulletins qui en donnent une."""
    return [(r[0], r[1], int(r[4])) for r in rows if r[4] and r[4].isdigit() and int(r[4]) > 0]


def lowered(limits, rows):
    """Seuils par mois, abaisses au premier quart des limites nord quand il est plus bas."""
    out = dict(limits)
    for m in {r[1] for r in rows}:
        out[m] = min(out[m], int(np.percentile([z for _, k, z in rows if k == m], QUARTER) // 100 * 100))
    return out


def missed(limits, rows):
    """Bulletins ou la neige commence plus bas que le seuil. -> [nombre, total]"""
    return [sum(z < limits[m] for _, m, z in rows), len(rows)]


def fit():
    with open(PATH, encoding="utf-8") as f:
        rows = north(json.load(f))
    with open(os.path.join(RESULTS, "snow.json"), encoding="utf-8") as f:
        before = {int(k): v for k, v in json.load(f)["above_m"].items()}
    limits = lowered(before, rows)
    cross = {}
    for name, parity in (("even_to_odd", 0), ("odd_to_even", 1)):
        learn, check = ([r for r in rows if (r[0] % 2 == parity) is same] for same in (True, False))
        cross[name] = {"before": missed(before, check), "after": missed(lowered(before, learn), check)}
    apart = [missed(lowered(before, [r for r in rows if r[0] != y]), [r for r in rows if r[0] == y]) for y in sorted({r[0] for r in rows})]
    outings = [r for which in (0, 1) for r in snow.load(which) if r]
    out = {"source": "Meteo-France, bulletins du massif du Mont-Blanc, limite d'enneigement continu en versant nord, Licence Ouverte 2.0",
           "years": [min(r[0] for r in rows), max(r[0] for r in rows)], "bulletins": len(rows), "quarter": QUARTER,
           "above_m": limits, "missed": {"before": missed(before, rows), "after": missed(limits, rows)}, "unseen_years": cross,
           "one_year_out": [sum(a for a, _ in apart), sum(n for _, n in apart)],
           "outings": {"before": snow._score(outings, before), "after": snow._score(outings, limits)}}
    with open(os.path.join(RESULTS, "snow_bulletins.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    {"fetch": fetch, "fit": fit}[sys.argv[1]]()
