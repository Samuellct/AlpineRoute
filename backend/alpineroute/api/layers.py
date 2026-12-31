# calques dev (cout, altitude) : grille du calcul -> PNG colore + bornes WGS84
# rendus une fois a la fin du job, gardes avec lui (quelques centaines de Ko)

import io

import numpy as np
from PIL import Image

from alpineroute.config import NODATA_VALUE

MAX_DIM = 500       # cote max du PNG, sous-echantillonne au-dela
IMPASSABLE = 1e6    # cout au-dessus = infranchissable, en noir


# memes couleurs que la legende, overlay.scale* dans frontend/src/design/tokens.json
RAMP = np.array([(0xfd, 0xe6, 0x8a), (0xd9, 0x77, 0x9b), (0x3b, 0x07, 0x64)])


def _ramp(norm, visible):
    """jaune (0) -> rose (0.5) -> violet fonce (1), alpha 180 sur les pixels visibles"""
    rgba = np.zeros(norm.shape + (4,), dtype=np.uint8)
    at = np.nan_to_num(norm)
    for i in range(3):
        rgba[..., i] = np.interp(at, (0, 0.5, 1), RAMP[:, i])
    rgba[..., 3] = np.where(visible, 180, 0).astype(np.uint8)
    return rgba


def _cost_rgba(cost):
    valid = np.isfinite(cost) & (cost > 0) & (cost != NODATA_VALUE)
    if not np.any(valid):
        return None
    impassable = valid & (cost >= IMPASSABLE)
    traversable = valid & (cost < IMPASSABLE)
    # echelle log, bornee aux centiles 2-98
    log_cost = np.where(traversable, np.log1p(np.where(traversable, cost, np.nan)), np.nan)
    vmin, vmax = np.nanpercentile(log_cost, 2), np.nanpercentile(log_cost, 98)
    if vmax - vmin < 0.01:
        vmax = vmin + 1
    rgba = _ramp(np.clip((log_cost - vmin) / (vmax - vmin), 0, 1), traversable)
    rgba[impassable] = (30, 30, 30, 200)
    return rgba


def _altitude_rgba(dem):
    valid = np.isfinite(dem) & (dem != NODATA_VALUE) & (dem > -500)
    if not np.any(valid):
        return None
    arr = np.where(valid, dem, np.nan)
    vmin, vmax = np.nanpercentile(arr, 2), np.nanpercentile(arr, 98)
    if vmax - vmin < 1:
        vmax = vmin + 100
    return _ramp(np.clip((arr - vmin) / (vmax - vmin), 0, 1), valid)


_RENDER = {"cost": _cost_rgba, "altitude": _altitude_rgba}


def render_layer(kind, grid, bbox_wgs84):
    """-> {"png": bytes, "bounds": {south, north, west, east}} ou None si grille vide"""
    with np.errstate(invalid="ignore"):
        rgba = _RENDER[kind](grid)
    if rgba is None:
        return None
    img = Image.fromarray(rgba, "RGBA")
    h, w = rgba.shape[:2]
    if h > MAX_DIM or w > MAX_DIM:
        scale = MAX_DIM / max(h, w)
        img = img.resize((int(w * scale), int(h * scale)), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"png": buf.getvalue(),
            "bounds": {"south": bbox_wgs84["lat_min"], "north": bbox_wgs84["lat_max"],
                       "west": bbox_wgs84["lon_min"], "east": bbox_wgs84["lon_max"]}}
