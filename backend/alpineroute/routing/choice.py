# arbitre : quel itineraire passe devant, quel que soit le moyen qui l'a produit
# fonctions pures, sans reseau ni fichier. L'ordre des candidats ne change jamais le resultat

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

from alpineroute.config import (
    CHOICE_MARGIN, CLIMB_MAX_M, CLIMB_MAX_SLOWDOWN, DETOUR_HIKING_SLOWDOWN, DETOUR_MAX_SLOWDOWN, HARD_STEP_KM,
)

ALPINE = 7              # cotation alpine ou via ferrata, au-dessus de T6
OFF_TRAIL_GRADE = 4     # quelques metres hors sentier au bout d'une route : comme du T4


@dataclass
class Candidate:
    kind: str                       # network, gpx, offtrail
    line: list                      # [[lon, lat, z], ...]
    hours: float
    hard: tuple = ()                # difficulty(), plus petit = plus facile
    barred: bool = False            # hors profil, ou trace dessinee sur glacier : jamais en premier
    route: Optional[dict] = None    # route au format Valhalla (network)
    name: str = ""                  # course connue, a l'ecran ; vide si on ne la suit qu'un peu
    climb_m: float = 0.0            # hors sentier calcule : metres qui grimpent
    walked: bool = False            # ecartee pour un bout dessine sur glacier, mais relevee sur le terrain pour l'essentiel
    usual: bool = True              # route habituelle du moteur, pas un raccourci essaye en plus
    finish: Optional[Callable] = field(default=None, compare=False)   # -> resultat complet, raccords a maille fine


def difficulty(km_by_grade):
    """{cotation: km} -> longueurs cumulees de la plus dure a T2, chacune au doublement pres : 6,1 km de T2 ne sont pas
    plus durs que 5,8, et moins de 50 m d'une cotation ne comptent pas."""
    total, out = 0.0, []
    for g in range(ALPINE, 1, -1):
        total += km_by_grade.get(g, 0.0)
        out.append(0 if total < HARD_STEP_KM / 2 else 1 + round(math.log2(max(total / HARD_STEP_KM, 1))))
    return tuple(out)


def _order(c):
    # la geometrie en dernier : deux candidats a egalite partout sortent toujours dans le meme ordre
    return c.hours, len(c.line), c.kind, c.line[len(c.line) // 2][:2]


def on_paths(candidates, walked=False):
    """Le moins difficile de ceux qu'aucun autre ne bat d'au moins CHOICE_MARGIN de leur duree. None si rien.
    walked : avec les courses relevees pour l'essentiel"""
    ok = [c for c in candidates if not c.barred or walked and c.walked]
    if not ok:
        return None
    best = min(c.hours for c in ok)
    return min((c for c in ok if c.hours * (1 - CHOICE_MARGIN) <= best), key=lambda c: (c.hard, *_order(c)))


def leaves_paths(hours, off_hours, activity, served):
    """Le hors sentier passe-t-il devant un chemin connu ? served() : il longe des sentiers du profil (alpinisme)"""
    if hours <= off_hours * DETOUR_MAX_SLOWDOWN:
        return False
    if activity == "hiking":
        return hours > off_hours * DETOUR_HIKING_SLOWDOWN
    return not served()


def before_climb(off, candidates):
    """Ce qui passe devant un hors sentier qui grimpe : deja parcouru, et pas deux fois plus long. -> Candidate ou None"""
    if off.climb_m <= CLIMB_MAX_M:
        return None
    return on_paths([c for c in candidates if c.kind != "offtrail" and c.hours <= off.hours * CLIMB_MAX_SLOWDOWN], walked=True)


def choose(candidates, activity, served):
    """Premier choix parmi tous les moyens. served(candidat hors sentier). -> Candidate ou None"""
    known = on_paths([c for c in candidates if c.kind != "offtrail"])
    off = min((c for c in candidates if c.kind == "offtrail" and not c.barred), key=_order, default=None)
    if off is not None and (ahead := before_climb(off, candidates)) is not None:
        return ahead
    if known is None or off is None:
        return known or off
    fastest = min(c.hours for c in candidates if c.kind != "offtrail" and not c.barred)
    return off if leaves_paths(fastest, off.hours, activity, lambda: served(off)) else known
