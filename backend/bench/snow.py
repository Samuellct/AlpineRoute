# neige probable par mois et par altitude, calee sur les sorties datees de camptocamp autour du Mont-Blanc
#   python -m bench.snow fetch    # une requete toutes les 2 s, reprend ou il s'etait arrete
#   python -m bench.snow fit      # seuils, puis controle sur des sorties jamais lues au calage -> results/snow.json
# les textes sont sous CC BY-NC-ND : mesure interne, seuls les comptes et les seuils sont publies

import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request

API = "https://api.camptocamp.org/outings"
RAW_DIR = os.environ.get("ALPINEROUTE_SNOW_DIR", "D:/CodingData/AlpineRoute/bench/neige")
BBOX = "752000,5740000,790000,5790000"      # web mercator : Contamines, Mont Blanc, Argentiere
ACTS = "hiking,mountain_climbing,snow_ice_mixed,skitouring,snowshoeing"
YEARS = range(2016, 2027)
PER_MONTH = 100         # sorties tirees au sort par mois de l'annee, pour le calage
CHECK_PER_MONTH = 50    # les suivantes du meme tirage, pour le controle
PAUSE_S = 2.0
SEED = 7


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        out = json.load(r)
    time.sleep(PAUSE_S)
    return out


def _path(name):
    return os.path.join(RAW_DIR, name)


def _month_ids(month):
    """Toutes les sorties d'un mois, annees confondues."""
    path = _path(f"liste_{month:02d}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    ids = []
    for year in YEARS:
        end = 28 if month == 2 else 30
        q = dict(bbox=BBOX, act=ACTS, limit=100, date=f"{year}-{month:02d}-01,{year}-{month:02d}-{end}")
        ids += [d["document_id"] for d in _get(API + "?" + urllib.parse.urlencode(q))["documents"]]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ids, f)
    return ids


def _draw(month):
    """(calage, controle) d'un mois : tirage fixe, sans recouvrement."""
    ids = sorted(set(_month_ids(month)))
    random.Random(SEED + month).shuffle(ids)
    return ids[:PER_MONTH], ids[PER_MONTH:PER_MONTH + CHECK_PER_MONTH]


def fetch():
    os.makedirs(RAW_DIR, exist_ok=True)
    draws = [sum(_draw(m), []) for m in range(1, 13)]
    # un de chaque mois a tour de role : un arret en route laisse un jeu equilibre
    order = [ids[i] for i in range(PER_MONTH + CHECK_PER_MONTH) for ids in draws if i < len(ids)]
    for n, i in enumerate(order):
        path = _path(f"{i}.json")
        if os.path.exists(path):
            continue
        try:
            doc = _get(f"{API}/{i}")
        except OSError as e:
            print(i, e, flush=True)
            time.sleep(10)
            continue
        with open(path, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False)
        if n % 50 == 0:
            print(n, "/", len(order), flush=True)


# --- lecture d'une sortie ---
# une sortie donne des bandes de 100 m, avec ou sans neige. Rien de dit = rien de compte, jamais "sans neige"

BAND_M = 100
SNOW = r"(?:neige|névé|neve|poudre|poudreuse|enneigé\w*|snow)"
# "pas de neige", "plus de neige", "sans neige", "terrain sec", "déneigé"
BARE = re.compile(r"(?:\b(?:pas|plus|aucune?|sans|zéro|0)\b(?:\s+(?:du tout|encore|trop|de|d'|la|une))*\s+(?:trace de |résidu de )?" + SNOW
                  + r")|déneigé\w*|\bentièrement sec|\bterrain sec|\btout est sec|\bconditions? sèches?|\btotalement sè?ch?e?\b|\bsnow[- ]?free", re.I)
WEATHER = re.compile(r"(?:chutes?|averses?|tempêtes?) de neige|snow ?storm|storm|neiges? sur les sommets|risque de neige|neige (?:annoncée|prévue)|canon\w* à neige|(?:mont|col|dôme|refuge) (?:de la |des )?neiges?"
                     r"|dôme de neige|aiguille de neige|pneus? neige", re.I)
HAS = re.compile(SNOW, re.I)
BELOW = re.compile(r"(?:sous|en dessous de|jusqu'à|avant)\s+(?:les?\s+)?(\d{4})\s*m?", re.I)


def read(doc):
    """-> {month, snow: [altitudes en neige], bare: [altitudes sans neige]} ou None"""
    low, high = doc.get("elevation_min") or doc.get("elevation_access"), doc.get("elevation_max")
    if not high or not 500 < high < 4900:
        return None
    text = " ".join(str(x.get(k) or "") for x in doc["locales"] for k in ("title", "summary", "conditions", "description"))
    text = WEATHER.sub(" ", text)
    bare = BARE.search(text)
    snow = HAS.search(BARE.sub(" ", text))
    line = doc.get("elevation_up_snow") or doc.get("elevation_down_snow")     # la neige commence la
    out = dict(month=int(doc["date_start"][5:7]), snow=[], bare=[])
    low = min(low or high, high)
    if line and low <= line <= high:
        out["snow"] = list(range(int(line), int(high) + 1, BAND_M))
        out["bare"] = list(range(int(low), int(line), BAND_M))
    elif snow:
        out["snow"] = [int(high)]       # quelque part sur la course : au moins vers le haut
        under = BELOW.search(text) if bare else None
        if under and low < int(under[1]) < high:
            out["bare"] = list(range(int(low), int(under[1]), BAND_M))
    elif bare:
        out["bare"] = list(range(int(low), int(high) + 1, BAND_M))
    return out if out["snow"] or out["bare"] else None


# --- calage ---

AIM = 0.9               # vise au calage, pour tenir 80 % sur les sorties de controle
STEP = 100
CLIMB_M = 500           # choix d'auteur : d'un mois a l'autre la neige ne remonte pas de plus que ca. Sans ski, juin et octobre sont mal decrits


def load(which):
    """Sorties lues du calage (0) ou du controle (1)."""
    out = []
    for month in range(1, 13):
        for i in _draw(month)[which]:
            if os.path.exists(_path(f"{i}.json")):
                with open(_path(f"{i}.json"), encoding="utf-8") as f:
                    out.append(read(json.load(f)))
    return out


def _share(rows, limits, key):
    """Part des altitudes signalees, chaque sortie pesant autant."""
    hit = [sum(z >= limits[r["month"]] for z in r[key]) / len(r[key]) for r in rows if r[key]]
    return round(sum(hit) / len(hit), 3) if hit else None


def _threshold(rows, month):
    """Seuil le plus haut qui signale, pour AIM des sorties du mois, toute la neige rapportee et pas seulement le haut.
    Juge sur les bandes, il placerait la neige de janvier a 1600 m alors qu'on chausse plus bas."""
    first = sorted(min(r["snow"]) for r in rows if r["month"] == month and r["snow"])
    return int(first[int(len(first) * (1 - AIM))] // STEP * STEP)


def thresholds(rows):
    raw = {m: _threshold(rows, m) for m in range(1, 13)}
    out = dict(raw)
    for _ in range(2):      # deux tours : decembre et janvier se touchent
        for m in range(1, 13):
            out[m] = min(out[m], out[(m - 2) % 12 + 1] + CLIMB_M, out[m % 12 + 1] + CLIMB_M)
    return raw, out


def _score(rows, limits, months=range(1, 13)):
    rows = [r for r in rows if r["month"] in months]
    return dict(with_snow=sum(bool(r["snow"]) for r in rows), recall=_share(rows, limits, "snow"),
                without_snow=sum(bool(r["bare"]) for r in rows), false_alarms=_share(rows, limits, "bare"))


def fit():
    raw = [load(0), load(1)]
    train, check = [[r for r in rows if r] for rows in raw]
    raw_limits, limits = thresholds(train)
    out = {"source": "camptocamp.org, sorties datees autour du Mont-Blanc, textes non publies", "years": [YEARS[0], YEARS[-1]],
           "read": [len(r) for r in raw], "usable": [len(train), len(check)], "aim": AIM, "above_m": limits, "before_smoothing_m": raw_limits,
           "outings_with_snow": {m: sum(r["month"] == m and bool(r["snow"]) for r in train) for m in limits},
           "train": _score(train, limits), "check": _score(check, limits),
           "check_summer": _score(check, limits, range(6, 10)), "check_shoulder": _score(check, limits, (5, 10, 11))}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "snow.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    {"fetch": fetch, "fit": fit}[sys.argv[1]]()
