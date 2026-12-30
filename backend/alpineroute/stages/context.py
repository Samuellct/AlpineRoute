# objets qui circulent entre les etages, progression, zones de l'utilisateur et couches optionnelles

import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from alpineroute.config import DB_PATH
from alpineroute.cost.zones import is_forbidden, usable, zone_area
from alpineroute.db.crud import list_zones
from alpineroute.routing import check

logger = logging.getLogger(__name__)


# poids SSE par etape (total = 100%)
_STEP_WEIGHTS = {
    "network": 5,
    "gpx_graph": 2,
    "bbox": 0,
    "cache": 1,
    "dem": 30,
    "terrain": 12,
    "worldcover": 5,
    "glacier": 5,
    "osm": 5,
    "cost": 5,
    "zones": 2,
    "pathfinding": 22,
    "result": 6,
}


def _progress(callback, step, pct_within_step=1.0):
    """Envoie le progress SSE. pct_within_step = 0..1 dans l'etape courante."""
    if callback is None:
        return

    steps = list(_STEP_WEIGHTS.keys())
    idx = steps.index(step)
    base = sum(_STEP_WEIGHTS[s] for s in steps[:idx])
    current = base + _STEP_WEIGHTS[step] * pct_within_step
    callback(int(current), step)


def _wrap_dem_progress(callback):
    """Convertit le callback get_dem(step, i, n) en progress global."""
    if callback is None:
        return None

    def _dem_cb(step, current, total):
        pct = current / total if total > 0 else 0
        _progress(callback, "dem", pct)

    return _dem_cb


class ProgressReporter:
    def __init__(self, callback=None):
        self.callback = callback
        self.last = 0

    def _emit(self, pct, step):
        # la passe fine refait les memes etapes : la barre ne recule jamais
        self.last = max(self.last, pct)
        self.callback(self.last, step)

    def __call__(self, step, pct=1.0):
        _progress(self.callback and self._emit, step, pct)

    def dem_callback(self):
        return _wrap_dem_progress(self.callback and self._emit)


@dataclass
class Ctx:
    req: object
    start: tuple
    end: tuple
    profile: object
    max_diff: Optional[int]
    progress: ProgressReporter
    warnings: list = field(default_factory=list)
    degraded: list = field(default_factory=list)
    fallbacks: list = field(default_factory=list)   # replis pris, dans l'ordre
    resolution: Optional[float] = None   # maille du calcul : demandee, sinon choisie par fit_grid
    beyond_factor: float = 1.0      # surcout hors sentier au-dela de la pente du profil
    free: bool = False          # vrai : le profil ne ferme plus rien, tout est signale
    opened: bool = False        # vrai : hors sentier permis sur relief a 30 m et en espace interdit, et signale
    closed: bool = False        # du terrain de ce genre a ete ferme pendant ce calcul
    coarse_outside: bool = False    # hors de l'edition, le relief venait de Copernicus
    zones: Optional[list] = None    # zones actives de l'utilisateur, lues une fois par calcul

    reaches: dict = field(default_factory=dict)     # marche autour des points demandes, une fois par calcul

    def __post_init__(self):
        if self.resolution is None:
            self.resolution = getattr(self.req, "resolution", None)     # une ligne fournie n'a pas de maille

    @property
    def trail_max_grade(self):
        """Sentiers plus durs traites comme du terrain nu."""
        return None if self.free else self.max_diff

    def fallback(self, frm, to, reason):
        logger.info("repli %s -> %s : %s", frm, to, reason)
        self.fallbacks.append({"from": frm, "to": to, "reason": reason})

    def degrade(self, layer):
        if layer not in self.degraded:
            self.degraded.append(layer)


@dataclass
class HybridLeg:
    """Raccord reseau + raster. kind : exit (reseau puis raster), entry (raster puis reseau),
    gpx_forward (reseau + GPX puis raster), gpx_reverse (raster puis GPX + reseau)."""
    kind: str
    point: tuple            # bout du raster cote reseau
    valhalla: Optional[dict]
    gpx: Optional[dict] = None

    @property
    def raster_starts_here(self):
        return self.kind in ("exit", "gpx_forward")


@dataclass
class NetworkPlan:
    strategy: str = "raster"
    valhalla_up: bool = False
    valhalla_result: Optional[dict] = None
    detour: bool = False        # le premier choix du reseau en fait un : un pont peut le reparer
    hybrid: Optional[HybridLeg] = None
    gpx_result: Optional[dict] = None
    nets: list = field(default_factory=list)    # candidats du reseau dans le profil, cf routing/choice.py
    oop: Optional[dict] = None
    refused: Optional[dict] = None   # trace GPX hors profil, gardee en alternative signalee


@dataclass
class TerrainBundle:
    bbox_l93: dict
    bbox_wgs84: dict
    dem: np.ndarray
    transform: object
    dem_info: dict
    dem_res: float
    slope: np.ndarray
    base: np.ndarray        # s/m hors sentier (= le cache)
    nodata_mask: np.ndarray
    glacier_mask: Optional[np.ndarray]
    trail_cost: Optional[np.ndarray]
    barrier_masks: Optional[dict]
    segments_loaded: bool
    glacier_trail: Optional[np.ndarray] = None   # segment enregistre, sans sentier OSM, sur glacier
    ferrata: Optional[np.ndarray] = None    # segments de via ferrata, si le profil les exclut
    segment_cells: Optional[np.ndarray] = None   # segment enregistre, sans sentier OSM
    coarse: Optional[np.ndarray] = None     # relief a 30 m, pente non verifiee

    def drop_cost_inputs(self):
        # plus utiles une fois le cout compose, on libere avant le pathfinding
        self.base = self.nodata_mask = None

    @property
    def on_trail(self):
        return None if self.trail_cost is None else self.trail_cost < 1.0


@dataclass
class RasterPass:
    """Une grille prete pour le moteur."""
    terrain: TerrainBundle
    cost: np.ndarray        # s/m a plat ; inf = mur
    start_rc: tuple
    end_rc: tuple
    resolution: float
    is_open: Optional[np.ndarray] = None    # cellules franchissables, gardees quand le cout est consomme


# --- zones personnelles ---

def _user_zones(ctx):
    if ctx.zones is None:
        try:
            ctx.zones = list_zones(DB_PATH, active_only=True)
        except (sqlite3.Error, OSError) as e:
            logger.warning("zones utilisateur echec (non bloquant): %s", e)
            ctx.degrade("user_zones")
            ctx.zones = []
        bad = [z for z in ctx.zones if not usable(z)]
        if bad:
            ctx.zones = [z for z in ctx.zones if z not in bad]
            ctx.warnings.append({"code": "zone_skipped",
                                 "message": "Zones ignorées, contour illisible : "
                                            + ", ".join(z["name"] for z in bad) + ". À redessiner."})
    return ctx.zones


def _forbidden(ctx):
    """Emprise des zones interdites, None s'il n'y en a pas."""
    zones = [z for z in _user_zones(ctx) if is_forbidden(z)]
    return zone_area(zones) if zones else None


def _in_forbidden(ctx, point):
    area = _forbidden(ctx)
    return area is not None and check.around([point], 1).intersects(area)


PROFILE_REASON_TEXT = {
    "grade": "cotation au-dessus du profil",
    "via_ferrata": "via ferrata",
    "glacier": "glacier",
    "slope": "pente trop raide",
    "zone": "zone interdite",
    "unverified_slope": "pente non vérifiée",
    "protected": "hors sentier interdit",
    "drawn": "trace dessinée sur glacier",
}


def _fr(v):
    return f"{v:.1f}".replace(".", ",")


def _reasons_text(reasons):
    return ", ".join(PROFILE_REASON_TEXT[r] for r in reasons)


# couches optionnelles : panne = calcul sans elle + avertissement, et pas de cache
_LAYER_LABELS = {
    "relief": "une partie du relief",
    "junctions": "raccords au sentier",
    "gpx_graph": "traces GPX",
    "summary": "durée et ensoleillement",
    "segments_typed": "détail par tronçon",
    "landcover": "occupation du sol",
    "glacier": "glaciers",
    "osm_trails": "sentiers OSM",
    "osm_barriers": "obstacles OSM",
    "segments": "segments enregistrés",
    "user_zones": "zones personnelles",
    "protected": "espaces protégés",
}


def _optional_layer(name, degraded, fn, *args, **kwargs):
    """Appelle fn ; si ca plante, note la couche dans degraded et renvoie None."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        logger.warning("couche %s indisponible (non bloquant): %s", name, e)
        if name not in degraded:
            degraded.append(name)
        return None


def _layers_warning(degraded):
    labels = ", ".join(_LAYER_LABELS.get(n, n) for n in degraded)
    return {
        "code": "layer_unavailable",
        "message": f"Calcul fait sans : {labels} (source indisponible).",
        "layers": list(degraded),
    }
