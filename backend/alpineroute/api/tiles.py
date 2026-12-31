# fichiers de la carte affichee (fond, relief), prepares avec l'edition et lus par morceaux (Range)
# rien ici n'entre dans le calcul : le manifeste de la carte est a part

import json
import logging
import os

from fastapi.responses import FileResponse

from alpineroute.config import EDITION_DIR
from alpineroute.dem import edition
from alpineroute.utils import DataNotFoundError

logger = logging.getLogger(__name__)
NAMES = ("basemap", "relief")


def _folder():
    v = edition.version()
    return os.path.join(EDITION_DIR, v, "map") if v else None


def files():
    """{nom: description} des fichiers presents, vide sans edition."""
    folder = _folder()
    if folder is None:
        return {}
    try:
        with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as f:
            m = json.load(f)
    except OSError:
        return {}
    except ValueError:
        logger.warning("manifeste de la carte illisible: %s", folder)
        return {}
    return {n: {**m[n], "url": f"/v1/map/{n}.pmtiles"} for n in NAMES
            if n in m and os.path.isfile(os.path.join(folder, f"{n}.pmtiles"))}


def response(name):
    if name not in files():
        raise DataNotFoundError(f"carte absente: {name}")
    return FileResponse(os.path.join(_folder(), f"{name}.pmtiles"), media_type="application/vnd.pmtiles", headers={
        "Cache-Control": "public, max-age=3600",
        # deja compresse, et un morceau demande doit arriver tel quel : le middleware gzip passe son tour
        "Content-Encoding": "identity"})
