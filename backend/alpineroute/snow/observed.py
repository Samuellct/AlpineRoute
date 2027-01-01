# neige vue le long d'un trace, lue dans les grilles deja faites. Aucun reseau ici

from dataclasses import dataclass

import numpy as np
import rasterio

from alpineroute.config import SNOW_WINDOW_DAYS
from alpineroute.snow.scenes import UNKNOWN, stored


@dataclass
class Seen:
    state: np.ndarray       # UNKNOWN, BARE ou SNOW par point, cf scenes.py
    day: np.ndarray         # ordinal du jour de l'image, 0 si inconnu
    days: list              # images regardees, la plus recente d'abord


def along(xy, trip_day, folder=None):
    """Derniere image qui voit le sol en chaque point L93, a SNOW_WINDOW_DAYS au plus avant la sortie. None sans image."""
    near = sorted((d for d in stored(folder) if 0 <= (trip_day - d).days <= SNOW_WINDOW_DAYS), reverse=True)
    if not near:
        return None
    paths = stored(folder)
    state, day, read = np.zeros(len(xy), np.uint8), np.zeros(len(xy), int), []
    for d in near:
        left = state == UNKNOWN
        if not left.any():
            break
        try:
            with rasterio.open(paths[d]) as ds:
                # hors du rectangle : 0, donc inconnu
                found = np.fromiter((v[0] for v in ds.sample(xy[left])), np.uint8, int(left.sum()))
        except (KeyError, rasterio.errors.RasterioError):
            continue        # effacee entre-temps
        read.append(d)
        state[left] = found
        day[np.flatnonzero(left)[found != UNKNOWN]] = d.toordinal()
    return Seen(state, day, read) if read else None
