# en-tetes communs pour toute requete sortante (des services publics refusent l'UA httpx par defaut, 406)

import os
import tomllib

_PYPROJECT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")


def _version():
    # version synchro par semantic-release dans backend/pyproject.toml
    try:
        with open(_PYPROJECT, "rb") as f:
            return tomllib.load(f)["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return "dev"


USER_AGENT = f"AlpineRoute/{_version()} (+https://github.com/Samuellct/AlpineRoute)"
HEADERS = {"User-Agent": USER_AGENT}

# pour GDAL (/vsicurl/ WorldCover)
GDAL_HTTP_OPTIONS = {"GDAL_HTTP_USERAGENT": USER_AGENT}
