# etage 3 : surface de cout, et murs du profil

import logging

import numpy as np

from alpineroute.config import ALPINE_FREE_DEG, CLOSED_FACTOR, NODATA_VALUE, STEP_FACTOR, STREAM_CROSSING_PENALTY
from alpineroute.cost.protected import forbidden_mask
from alpineroute.cost.steep import open_ends, slope_limits, steep_walls
from alpineroute.cost.surface import compose_cost
from alpineroute.cost.zones import is_forbidden, rasterize_user_zones
from alpineroute.stages.context import _optional_layer, _user_zones

logger = logging.getLogger(__name__)


def _apply_barriers(cost, barrier_masks):
    bmask = barrier_masks["barrier_mask"]
    smask = barrier_masks["stream_mask"]
    # barrieres -> infranchissable, ruisseaux -> penalite
    cost[bmask] = np.inf
    cost[smask] *= STREAM_CROSSING_PENALTY
    logger.info("barriers: %d blocked, %d stream px", bmask.sum(), smask.sum())


def _apply_zones(ctx, cost, transform):
    ctx.progress("zones", 0)
    user_zones = _user_zones(ctx)
    if user_zones:
        # sans issue autrement, une zone interdite redevient tres chere, et le trace est signale
        zone_grid = rasterize_user_zones(user_zones, transform, cost.shape, walls=not ctx.free)
        if zone_grid is not None:
            cost *= zone_grid
            logger.info("zones appliquees: %d zones actives", len(user_zones))
    ctx.progress("zones", 1.0)


def build_cost(ctx, terrain):
    """Etage 3 : une seule composition du cout (hit et miss), obstacles, zones. -> grille, inf = mur"""
    avoid = getattr(ctx.profile, "avoid_glacier", True)
    cost = compose_cost(terrain.base, terrain.slope, terrain.nodata_mask, terrain.trail_cost,
                        terrain.glacier_trail if avoid else None, None if avoid else terrain.glacier_mask)
    if terrain.barrier_masks is not None:
        _apply_barriers(cost, terrain.barrier_masks)
    ctx.progress("cost", 1.0)
    _apply_zones(ctx, cost, terrain.transform)
    return cost


def _block_glaciers(ctx, cost, glacier_mask, start_rc, end_rc):
    """Profil sans glacier : le glacier devient un mur, sauf aux abords du depart et de l'arrivee."""
    if glacier_mask is None or ctx.profile is None or ctx.free or getattr(ctx.profile, "glacier", False):
        return
    cost[open_ends(glacier_mask.copy(), (start_rc, end_rc), ctx.resolution)] = np.inf


def _block_steep(ctx, cost, terrain, start_rc, end_rc):
    """Hors sentier, la pente au-dela du profil devient un mur. Hors profil, restent les limites de l'alpinisme."""
    if ctx.profile is None:
        return
    walls = steep_walls(terrain.slope, terrain.dem, None if ctx.free else ctx.profile, ctx.resolution,
                        terrain.on_trail, (start_rc, end_rc))
    logger.info("pente hors profil: %.1f%% de la zone", 100 * walls.mean())
    # pente abaissee par l'alpiniste : ses ressauts commencent la
    alpine = not ctx.free and getattr(ctx.profile, "activity", "hiking") == "alpinism"
    step = terrain.slope > (slope_limits(ctx.profile)[0] if alpine else ALPINE_FREE_DEG)
    cost[step if terrain.on_trail is None else step & ~terrain.on_trail] *= STEP_FACTOR
    cost[walls] = np.inf


def _close_unverified(ctx, cost, terrain, start_rc, end_rc):
    """Hors sentier, ferme le relief a 30 m (il efface des barres rocheuses) et les espaces ou ce profil n'a
    pas le droit de quitter les sentiers. Rouvert, ce terrain reste plus cher : en faire le moins possible."""
    shut = _optional_layer("protected", ctx.degraded, forbidden_mask, terrain.bbox_l93, terrain.transform,
                           cost.shape, ctx.profile)
    if terrain.coarse is not None:
        shut = terrain.coarse if shut is None else shut | terrain.coarse
    if shut is None:
        return
    if terrain.on_trail is not None:
        shut = shut & ~terrain.on_trail
    if ctx.opened or ctx.free:
        cost[shut] *= CLOSED_FACTOR
        return
    shut = open_ends(shut.copy(), (start_rc, end_rc), ctx.resolution)
    ctx.closed = ctx.closed or bool(shut.any())
    cost[shut] = np.inf


BLOCK_TEXT = {
    "cliff": "une falaise",
    "water": "un cours d'eau, un lac ou une voie rapide",
    "slope": "une pente trop raide",
    "glacier": "un glacier",
    "protected": "un espace où le hors sentier est interdit, ou au relief mal connu",
    "zone": "une zone interdite",
    "relief": "un relief inconnu",
}


def name_walls(ctx, p, path, shut):
    """Premier obstacle d'un trace qui traverse des murs. -> {reason, km} ou None"""
    t, r, c = p.terrain, *path.T
    on = shut[r, c]
    if not on.any():
        return None
    i = int(np.argmax(on))
    here = r[i], c[i]
    km = float(np.hypot(*np.diff(path[:i + 1], axis=0).T).sum()) * p.resolution / 1000

    def at(mask):
        return mask is not None and bool(mask[here])
    bars = t.barrier_masks or {}
    zones = [z for z in _user_zones(ctx) if is_forbidden(z)]
    if t.dem[here] == NODATA_VALUE:
        reason = "relief"
    elif at(bars.get("cliff_mask")):
        reason = "cliff"
    elif at(bars.get("barrier_mask")):
        reason = "water"
    elif not ctx.free and not getattr(ctx.profile, "glacier", False) and at(t.glacier_mask):
        reason = "glacier"
    elif at(rasterize_user_zones(zones, t.transform, shut.shape, walls=True) == np.inf if zones else None):
        reason = "zone"
    elif t.slope[here] > slope_limits(None if ctx.free else ctx.profile)[0]:
        reason = "slope"
    else:
        reason = "protected"
    return {"reason": reason, "km": round(km, 1)}
