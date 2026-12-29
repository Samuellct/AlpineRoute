# etage 3 : surface de cout, et murs du profil

import logging

import numpy as np

from alpineroute.config import CLOSED_FACTOR, STREAM_CROSSING_PENALTY
from alpineroute.cost.protected import forbidden_mask
from alpineroute.cost.steep import open_ends, steep_walls
from alpineroute.cost.surface import compose_cost
from alpineroute.cost.zones import rasterize_user_zones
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
    cost = compose_cost(terrain.base, terrain.slope, terrain.nodata_mask, terrain.trail_cost,
                        terrain.glacier_trail)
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
    walls = steep_walls(terrain.slope, None if ctx.free else ctx.profile, ctx.resolution,
                        terrain.on_trail, (start_rc, end_rc))
    logger.info("pente hors profil: %.1f%% de la zone", 100 * walls.mean())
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
