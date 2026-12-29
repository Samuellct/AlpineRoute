# decision du pipeline : branche prise, raison, replis ; seuil de detour 2D
import json
import os
from unittest.mock import patch

import pytest

from alpineroute.routing.network import is_detour_excessive
from alpineroute.utils import haversine_km

FIX = os.path.join(os.path.dirname(__file__), "..", "fixtures", "valhalla_p02.json")


@pytest.fixture
def p02():
    # vraie route Valhalla Chamonix -> Plan de l'Aiguille (lacets, 9,9 km pour 2,7 km a vol d'oiseau)
    with open(FIX, encoding="utf-8") as f:
        d = json.load(f)
    return tuple(d["start"]), tuple(d["end"]), d["route"]


def _line(a, b, n, z0=1000.0):
    pts = [(a[0] + (b[0] - a[0]) * i / (n - 1), a[1] + (b[1] - a[1]) * i / (n - 1)) for i in range(n)]
    return pts, [z0] * n


def _long_route(a, b):
    # 1 km a vol d'oiseau, 10 km de reseau
    far = (45.95, 6.90)
    c1, z1 = _line(a, far, 200)
    c2, z2 = _line(far, b, 200)
    coords = c1 + c2[1:]
    km = sum(haversine_km(*coords[i - 1], *coords[i]) for i in range(1, len(coords)))
    return {"coords": coords, "elevations": z1 + z2[1:], "distance_km": km, "duration_s": 9000,
            "snap_start_m": 5.0, "snap_end_m": 5.0}


class TestDetour2D:
    def test_route_ou_distance(self, p02):
        a, b, vr = p02
        # TODO P02 : lacets legitimes encore pris pour un detour (3,65 > 3), cf seuil a revoir
        assert is_detour_excessive(vr, a, b) is True
        assert is_detour_excessive(vr["distance_km"], a, b) is True

    def test_trajet_court_jamais_detour(self):
        assert is_detour_excessive(5.0, (45.90, 6.86), (45.9004, 6.86)) is False


class TestDecision:
    def _ctx(self, start, end):
        from alpineroute.stages import context
        from alpineroute.api.models import RouteRequest
        req = RouteRequest(start_lat=start[0], start_lon=start[1], end_lat=end[0], end_lon=end[1], save=False)
        return context.Ctx(req=req, start=start, end=end, profile=None, max_diff=None,
                            progress=context.ProgressReporter(None))

    def _plan(self, ctx, vr, up=True):
        from alpineroute.stages import network_plan
        with patch.object(network_plan, "valhalla_available", return_value=up), \
             patch.object(network_plan, "valhalla_route", return_value=vr), \
             patch.object(network_plan, "_profile_checker", return_value=lambda c: (set(), [])), \
             patch.object(network_plan, "route_via_gpx", return_value=None):
            return network_plan.plan_network(ctx)

    def test_reseau_direct_sans_repli(self):
        a, b = (45.90, 6.86), (45.92, 6.86)
        coords, z = _line(a, b, 50)
        vr = {"coords": coords, "elevations": z, "distance_km": 2.3, "duration_s": 1800,
              "snap_start_m": 5.0, "snap_end_m": 5.0}
        ctx = self._ctx(a, b)
        plan = self._plan(ctx, vr)
        assert plan.strategy == "network" and ctx.fallbacks == []

    def test_valhalla_absent_raison_portee(self):
        ctx = self._ctx((45.90, 6.86), (45.91, 6.87))
        plan = self._plan(ctx, None, up=False)
        assert plan.strategy == "raster"
        assert ctx.fallbacks == [{"from": "network", "to": "raster", "reason": "valhalla_down"}]

    def test_detour_raison_portee(self):
        a, b = (45.90, 6.86), (45.909, 6.86)
        ctx = self._ctx(a, b)
        plan = self._plan(ctx, _long_route(a, b))
        assert plan.strategy == "raster"
        assert {"from": "network", "to": "raster", "reason": "detour"} in ctx.fallbacks

    def test_decision_dans_la_reponse(self):
        from alpineroute import pipeline
        from alpineroute.stages import network_plan
        from alpineroute.api.models import RouteRequest
        a, b = (45.90, 6.86), (45.92, 6.86)
        coords, z = _line(a, b, 50)
        vr = {"coords": coords, "elevations": z, "distance_km": 2.3, "duration_s": 1800,
              "snap_start_m": 5.0, "snap_end_m": 5.0}
        req = RouteRequest(start_lat=a[0], start_lon=a[1], end_lat=b[0], end_lon=b[1], save=False)
        with patch.object(network_plan, "valhalla_available", return_value=True), \
             patch.object(network_plan, "valhalla_route", return_value=vr), \
             patch.object(network_plan, "_profile_checker", return_value=lambda c: (set(), [])):
            r = pipeline.run_pipeline(req)
        assert r["decision"] == {"branch": "network", "reason": "direct", "fallbacks": []}
