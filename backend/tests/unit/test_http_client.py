# exp G : User-Agent du projet sur toute requete sortante (pas de reseau)

import os
import tomllib

import httpx
import pytest
from unittest.mock import patch, MagicMock

from tests._synth import mock_client_factory

_PYPROJECT = os.path.join(os.path.dirname(__file__), "..", "..", "pyproject.toml")


def _version():
    with open(_PYPROJECT, "rb") as f:
        return tomllib.load(f)["project"]["version"]


def test_user_agent_format():
    from alpineroute.http_client import USER_AGENT
    assert USER_AGENT == f"AlpineRoute/{_version()} (+https://github.com/Samuellct/AlpineRoute)"


def _ua(req):
    return req.headers.get("user-agent", "")


def test_wfs_sends_ua():
    import alpineroute.dem.download as dl
    seen = []
    h = lambda r: httpx.Response(200, json={"type": "FeatureCollection", "features": []})
    with patch.object(dl.httpx, "Client", mock_client_factory(h, seen)):
        dl.discover_tiles({"xmin": 998386, "ymin": 6540644, "xmax": 1001264, "ymax": 6545233})
    assert seen and all(_ua(r).startswith("AlpineRoute/") for r in seen)


def test_copernicus_sends_ua(tmp_path):
    import alpineroute.dem.download as dl
    seen = []
    h = lambda r: httpx.Response(404)
    with patch.object(dl.httpx, "Client", mock_client_factory(h, seen)):
        dl.download_copernicus_tile("Copernicus_DSM_COG_10_N45_00_E006_00_DEM", str(tmp_path))
    assert seen and _ua(seen[0]).startswith("AlpineRoute/")


def test_valhalla_sends_ua():
    import alpineroute.routing.network as net
    with patch.object(net.httpx, "get", return_value=MagicMock(status_code=200)) as g:
        net.valhalla_available()
    assert g.call_args.kwargs["headers"]["User-Agent"].startswith("AlpineRoute/")


def test_worldcover_vsicurl_sets_gdal_ua():
    import rasterio
    import alpineroute.cost.landcover as lc
    got = {}

    def fake_open(path, *a, **k):
        got["ua"] = rasterio.env.getenv().get("GDAL_HTTP_USERAGENT")
        raise rasterio.errors.RasterioIOError("stop")

    with patch.object(lc.rasterio, "open", side_effect=fake_open):
        with pytest.raises(Exception):
            lc.load_worldcover_windowed({"lon_min": 6.86, "lat_min": 45.86, "lon_max": 6.87, "lat_max": 45.87})
    assert (got.get("ua") or "").startswith("AlpineRoute/")
