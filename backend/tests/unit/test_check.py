# controle final d'un trace contre le profil : glacier, cotation, pente, trace GPX refusee
from datetime import date
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, box

from alpineroute.stages import assembly, context, control, network_plan, persist
from alpineroute.api.models import HikerProfile, RouteRequest
from alpineroute.config import SNOW_LIKELY_ABOVE_M
from alpineroute.routing import check, gpx_graph, profile as prof
from alpineroute.utils import l93_to_wgs84

X0, Y0 = 1001000.0, 6542000.0
HIKE = HikerProfile(max_grade=2)
T4 = HikerProfile(max_grade=4)
ALPINE = HikerProfile(max_grade=6, glacier=True, climbing=True, activity="alpinism")


def _ll(x, y=0.0):
    lon, lat = l93_to_wgs84(X0 + x, Y0 + y)
    return lat, lon


def _feature(xs, y=0.0, **props):
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[*_ll(x, y)[::-1], 3000.0] for x in xs]},
            "properties": props}


def _ice(x0, x1):
    return gpd.GeoDataFrame(geometry=[box(X0 + x0, Y0 - 500, X0 + x1, Y0 + 500)], crs="EPSG:2154")


def _reasons(f):
    return [v["reason"] for v in f["properties"].get("out_of_profile") or []]


CLEAR = check.around([_ll(0), _ll(1000)])


def test_share_and_distance_come_from_the_geometry(no_glacier):
    no_glacier.return_value = _ice(200, 700)
    f = _feature([0, 1000], distance_km=9, glacier_pct=0)
    check.control(f, ALPINE, CLEAR)
    assert f["properties"]["distance_km"] == pytest.approx(1, abs=0.01)
    assert f["properties"]["glacier_pct"] == pytest.approx(50, abs=0.2)
    assert _reasons(f) == []
    check.control(f, HIKE, CLEAR)
    assert _reasons(f) == ["glacier"]


@pytest.mark.parametrize("x1, out", [(25, False), (45, False), (60, True)])
def test_glacier_around_the_start_is_free(no_glacier, x1, out):
    # 30 m d'abords, plus la precision des contours
    no_glacier.return_value = _ice(-100, x1)
    f = _feature([0, 1000])
    check.control(f, HIKE, CLEAR)
    assert _reasons(f) == (["glacier"] if out else [])


def test_unknown_outlines_are_not_zero(no_glacier):
    no_glacier.side_effect = OSError("contours")
    f = _feature([0, 1000], glacier_pct=0)
    assert check.control(f, HIKE, CLEAR) is False
    assert f["properties"]["glacier_pct"] is None


def _gpx(grade=None, kind=None, xs=(0, 500, 1000)):
    return {"gpx_coords": [(*_ll(x), 3000.0) for x in xs], "distance_km": 1.0, "dplus_m": 0, "dminus_m": 0,
            "gpx_sources": ["t.gpx"], "coverage": "full",
            "entry_portal": {"gpx_coords": _ll(0), "osm_coords": _ll(0)},
            "exit_portal": {"gpx_coords": _ll(1000), "osm_coords": _ll(1000)},
            "parts": [{"from_km": 0, "to_km": 1.0, "source": "t.gpx", "grade": grade, "segment_type": kind}]}


def _relief(deg):
    return lambda xy: {"dem": np.full(len(xy), 3000.0), "slope": np.full(len(xy), float(deg))}


def _trace(gpx, profile, deg=10, trails=None):
    with patch.object(check, "sample_line", _relief(deg)), patch.object(check, "nearby_trails", return_value=trails):
        r = check.trace_check(gpx, profile, profile.max_grade, CLEAR)
    return [v["reason"] for v in r["reasons"]], r


@pytest.mark.parametrize("grade, kind, profile, expected", [
    ("F", None, T4, ["grade"]), ("PD+", None, T4, ["grade"]), ("PD+", None, ALPINE, []),
    ("T3", None, T4, []), ("T3", None, HIKE, ["grade"]),
    (None, "via_ferrata", T4, ["via_ferrata"]), (None, "via_ferrata", ALPINE, []),
    (None, "via_ferrata", HikerProfile(max_grade=6, glacier=True, activity="alpinism"), ["via_ferrata"]),
    (None, "glacier", T4, []),
])
def test_trace_grades(grade, kind, profile, expected):
    assert _trace(_gpx(grade, kind), profile)[0] == expected


def test_trace_on_glacier(no_glacier):
    no_glacier.return_value = _ice(0, 1000)
    assert _trace(_gpx(), T4)[0] == ["glacier"]
    assert _trace(_gpx(), ALPINE)[0] == []


def test_trace_slope_off_trail_only():
    reasons, r = _trace(_gpx(), T4, deg=50)
    assert reasons == ["slope"] and r["passages"][0]["max_deg"] == 50
    trail = gpd.GeoDataFrame({"trail_class": ["trail_t3"]}, geometry=[LineString([(X0, Y0), (X0 + 1000, Y0)])], crs="EPSG:2154")
    assert _trace(_gpx(), T4, deg=50, trails=trail)[0] == []
    assert _trace(_gpx(), HIKE, deg=50, trails=trail)[0] == ["slope"]     # T3 : pas un sentier pour lui
    assert _trace(_gpx(), ALPINE, deg=50)[0] == []


def test_finished_route_on_hard_trail_leaves_the_profile(no_glacier):
    # etiquette rassurante ou pas, c'est la couche des sentiers qui parle
    t6 = gpd.GeoDataFrame({"trail_class": ["trail_t6", "trail_t1t2"]}, crs="EPSG:2154",
                          geometry=[LineString([(X0 + 400, Y0), (X0 + 1000, Y0)]), LineString([(X0, Y0), (X0 + 400, Y0)])])
    hard2 = HikerProfile(max_grade=2, glacier=True, activity="alpinism")
    with patch.object(check, "nearby_trails", return_value=t6), patch.object(check, "sample_line", return_value=None):
        f = _feature([0, 1000], origins=["osm_t2", "osm_t2"])
        assert control.fits(_ctx(hard2), f) is False
        assert _reasons(f) == ["grade"] and f["properties"]["out_of_profile"][0]["km"] == pytest.approx(0.6, abs=0.02)
        assert control.fits(_ctx(ALPINE), _feature([0, 1000], origins=["osm_t2", "osm_t2"]))
        # une traversee de quelques metres ne compte pas
        assert control.fits(_ctx(hard2), _feature([0, 420], origins=["osm_t2", "osm_t2"]))


def test_trace_without_relief_is_unchecked():
    with patch.object(check, "sample_line", return_value=None), patch.object(check, "nearby_trails", return_value=None):
        assert check.trace_check(_gpx("T2"), T4, 4, CLEAR)["unchecked"] == ["slope"]


def test_graph_keeps_grade_and_kind_by_part():
    g = gpx_graph.nx.DiGraph()
    g.add_edge(0, 1, gpx_source="a", grade="F", segment_type=None)
    g.add_edge(1, 2, gpx_source="b", grade=None, segment_type="glacier")
    net = gpx_graph.GpxNetwork(g, {i: (*_ll(500 * i), 3000.0) for i in range(3)})
    parts = gpx_graph._build_gpx_result(net, [0, 1, 2], None, None, "full")["parts"]
    assert [(p["source"], p["grade"], p["segment_type"]) for p in parts] == [("a", "F", None), ("b", None, "glacier")]
    assert parts[1]["from_km"] == parts[0]["to_km"] == pytest.approx(0.5, abs=0.01)


# --- cotation absente, controle partiel ---

def test_ungraded_paths_only():
    coords = [_ll(x) for x in (0, 500, 1000)]
    e = {"sac_scale": 0, "way_id": 1, "length_km": 0.5}
    segs = prof.sac_scale_segments([{**e, "from_idx": 0, "to_idx": 1, "use": "path"},
                                    {**e, "from_idx": 1, "to_idx": 2, "use": "road"}], coords)
    assert [s.get("ungraded", False) for s in segs] == [True, False]
    f = _feature([0, 500, 1000], sac_scale_segments=segs)
    check.control(f, T4, CLEAR)
    assert f["properties"]["ungraded_km"] == pytest.approx(0.5, abs=0.01)
    with patch.object(check, "sample_line", _relief(42)):
        assert check.ungraded_steep_m(f) == pytest.approx(500, abs=15)


def _ctx(profile):
    req = RouteRequest(start_lat=_ll(0)[0], start_lon=_ll(0)[1], end_lat=_ll(1000)[0], end_lon=_ll(1000)[1], save=False)
    return context.Ctx(req=req, start=_ll(0), end=_ll(1000), profile=profile, max_diff=profile.max_grade,
                        progress=context.ProgressReporter())


@pytest.mark.parametrize("profile, steep", [(HIKE, True), (T4, False)])
def test_ungraded_warning_is_stronger_for_beginners(profile, steep):
    ctx = _ctx(profile)
    f = _feature([0, 1000], ungraded_km=1.0, sac_scale_segments=[{"from_km": 0, "to_km": 1, "sac_scale": 0, "ungraded": True}])
    with patch.object(check, "sample_line", _relief(42)):
        text = control._ungraded_text(ctx, f)
    assert text.startswith("1,0 km sans cotation connue") and ("40°" in text) is steep


class _Reply:
    def __init__(self, code, body):
        self.status_code, self.text, self._body = code, str(body), body

    def json(self):
        return self._body


def test_edge_walk_failure_falls_back_piece_by_piece():
    coords = [_ll(10 * i) for i in range(101)]
    calls = []

    def post(path, payload):
        n = len(payload["shape"])
        calls.append((payload["shape_match"], n))
        first = payload["shape"][0]["lon"] == coords[0][1]
        if payload["shape_match"] == "edge_walk" or n == 101 or first:
            return _Reply(400, {"error_code": 443})
        km = 0.01 * (n - 1)
        with_shape = {"edges": [{"begin_shape_index": 0, "end_shape_index": n - 1, "length": km, "sac_scale": 5, "use": "path"}],
                      "shape": [(p["lat"], p["lon"]) for p in payload["shape"]]}
        return _Reply(200, with_shape)
    with patch.object(prof.valhalla_client, "post", post), \
         patch("alpineroute.routing.network.decode_valhalla_shape", lambda s: s):
        edges = prof.trace_edges(coords)
    assert calls[:2] == [("edge_walk", 101), ("walk_or_snap", 101)]
    assert prof.unchecked_km(edges) == pytest.approx(0.1, abs=0.002)
    assert [v["reason"] for v in prof.violations(coords, edges, HIKE)] == ["grade"] * 9
    r = prof.route_with_profile(None, None, HIKE, lambda *a, **k: {"coords": coords, "edges": edges}, lambda c: (set(), []))
    assert r["route"] is None and r["unchecked"] == ["grade", "via_ferrata"]


@pytest.mark.parametrize("code, refused", [(442, False), (171, False), (154, True)])
def test_valhalla_400_is_read(code, refused):
    from alpineroute.routing import network
    from alpineroute.utils import ValhallaError
    with patch.object(network.valhalla_client, "post", return_value=_Reply(400, {"error_code": code})):
        if refused:
            with pytest.raises(ValhallaError):
                network.valhalla_route(_ll(0), _ll(1000))
        else:
            assert network.valhalla_route(_ll(0), _ll(1000)) is None


# --- dans le pipeline ---

def _result(*features):
    r = {"status": "ok", "route": features[0], "strategy": "raster"}
    if len(features) > 1:
        r.update(routes=list(features), n_routes=len(features))
    return r


def test_control_demotes_or_swaps_the_main_route(no_glacier):
    no_glacier.return_value = _ice(300, 600)
    icy, dry = _feature([0, 1000]), _feature([0, 1000], y=800)
    ctx = _ctx(HIKE)
    r = control._control(ctx, _result(icy))
    assert r["status"] == "out_of_profile" and r["route"] is None and r["routes"] == [icy]
    assert [w["code"] for w in ctx.warnings] == ["no_route_in_profile"]
    ctx = _ctx(HIKE)
    r = control._control(ctx, _result(_feature([0, 1000]), dry))
    assert r["status"] == "ok" and r["route"] is dry
    assert [w["code"] for w in ctx.warnings] == ["out_of_profile_alternative"]


@pytest.mark.parametrize("profile, main", [(T4, False), (ALPINE, True)])
def test_refused_trace_is_kept_aside(no_glacier, profile, main):
    no_glacier.return_value = _ice(0, 1000)
    ctx = _ctx(profile)
    plan = context.NetworkPlan(strategy="raster", valhalla_up=True)
    leg = {"coords": [_ll(-5), _ll(0)], "distance_km": 0.005, "duration_s": 5}
    with patch.multiple(network_plan, _gpx_attempt=lambda *a: [_gpx("F")], _gpx_approach=lambda *a: leg,
                        _gpx_egress=lambda *a: None), \
         patch.object(check, "sample_line", _relief(50)), patch.object(check, "nearby_trails", return_value=None):
        found = network_plan.course(ctx, plan, None)
    if main:
        done, said, _ = found.finish()
        assert done["status"] == "ok" and plan.refused is None and said == ctx.warnings == []
        control._route_warnings(ctx, done)
        assert "steep_passages" in [w["code"] for w in ctx.warnings]
        return
    assert found is None and plan.gpx_result is None and ctx.warnings == []
    assert _reasons(plan.refused) == ["glacier", "grade", "slope"]
    r = control._control(ctx, assembly.only_course(plan.refused))
    assert r["status"] == "out_of_profile" and r["route"] is None
    assert r["routes"][0]["properties"]["glacier_pct"] > 80


def test_trace_drawn_on_ice(no_glacier):
    drawn = shapely.linestrings(check.to_l93([_ll(x)[::-1] for x in range(0, 1001, 100)]))
    f = _feature(list(range(0, 1001, 100)), origins=["gpx"] * 11)
    no_glacier.return_value = _ice(0, 1000)
    assert check.drawn_on_ice(f, drawn) and not check.drawn_on_ice(f, None)
    no_glacier.return_value = _ice(5000, 6000)
    assert not check.drawn_on_ice(f, drawn)


# --- neige plausible, avertissements gardes ---

SNOWY = [{"snow_likely": True, "glacier": False, "length_m": 1200}, {"snow_likely": False, "glacier": False, "length_m": 300}]


def test_snow_message():
    ctx = _ctx(T4)
    ctx.req.month = 1
    with patch.dict(SNOW_LIKELY_ABOVE_M, {1: 800}):
        text = control._snow_text(ctx, _feature([0, 1500], segments=SNOWY))
    assert text == "Neige probable en janvier dès 800 m, sur 1,2 km du tracé. Le calcul suppose un terrain sec."
    assert control._snow_text(ctx, _feature([0, 1500], segments=SNOWY[1:])) is None
    assert control._snow_text(ctx, _feature([0, 1500])) is None


def test_snow_message_with_an_image():
    ctx = _ctx(T4)
    ctx.req.date = date(2026, 7, 26)
    seen = [{**SNOWY[0], "snow_seen": "snow"}, {**SNOWY[0], "length_m": 300, "snow_seen": "unknown"}]
    f = _feature([0, 1500], segments=seen, snow_image={"days": ["2026-07-24"], "snow_m": 1200, "bare_m": 0, "unknown_m": 300})
    text = control._snow_text(ctx, f)
    assert text.startswith("Neige vue par satellite le 24 juillet, sur 1,2 km du tracé. Neige probable en juillet dès 2800 m, sur 300 m")
    assert "20 % du tracé masqué" in control._snow_image_text(ctx, f) and "avalanche" in control._snow_image_text(ctx, f)
    f["properties"]["snow_image"]["days"] = []
    assert control._snow_image_text(ctx, f) == "Pas d'image de neige utilisable pour le 26 juillet : règle par altitude et par mois."
    del f["properties"]["snow_image"]
    assert control._snow_image_text(ctx, f) is None


def test_saved_warnings_are_those_of_the_answer(_isolated_db):
    from alpineroute.db.crud import get_route
    ctx = _ctx(T4)
    ctx.req.save, ctx.req.month = True, 1
    ctx.warnings.append({"code": "dem_fallback", "message": "Relief 30 m."})
    r = control._control(ctx, _result(_feature([0, 1000], dplus_m=0, dminus_m=0, segments=SNOWY)))
    control._route_warnings(ctx, r)
    persist.persist(ctx, r)
    row = get_route(_isolated_db, r["saved_route_id"])
    assert row["warnings"] == ctx.warnings
    assert [w["code"] for w in row["warnings"]] == ["dem_fallback", "protected_unknown", "snow_possible"]   # aucune edition ici


def test_each_route_carries_its_own_warnings():
    ctx = _ctx(T4)
    steep = [{"length_m": 30, "max_deg": 50}]
    r = _result(_feature([0, 1000], segments=SNOWY), _feature([0, 1000], y=50, steep_passages=steep, segments=SNOWY))
    control._route_warnings(ctx, r)
    assert [w["code"] for w in r["routes"][1]["properties"]["warnings"]] == ["steep_passages", "snow_possible"]
    assert [w["code"] for w in ctx.warnings] == ["snow_possible"]


@pytest.mark.parametrize("dates, text", [
    (["2024-06-05", "2024-07-01"], "Glacier sur 500 m, contours de 2024. Crevasses non connues."),
    (["2003-08-13", "2024-07-01"], "Glacier sur 500 m, contours de 2003 à 2024. Crevasses non connues."),
    (None, "Glacier sur 500 m, contours sans date. Crevasses non connues."),
])
def test_glacier_is_said_even_when_allowed(no_glacier, dates, text):
    ice = _ice(200, 450)
    ice = gpd.GeoDataFrame(geometry=[ice.geometry[0], _ice(450, 700).geometry[0]], crs="EPSG:2154")
    if dates:
        ice["date"] = dates
    no_glacier.return_value = ice
    f = _feature([0, 1000])
    check.control(f, ALPINE, CLEAR)
    assert control._glacier_text(None, f) == text


def test_a_glacier_barely_touched_says_nothing(no_glacier):
    no_glacier.return_value = _ice(500, 515)
    f = _feature([0, 1000])
    check.control(f, ALPINE, CLEAR)
    assert control._glacier_text(None, f) is None


def test_drawn_part_is_told():
    import shapely
    f = _feature([0, 1000, 2000, 3000])
    f["properties"]["origins"] = ["osm", "osm", "gpx", "gpx"]
    drawn = shapely.linestrings([(X0 + 900, Y0), (X0 + 2500, Y0)])
    assert check.drawn_spans(f, drawn) == [pytest.approx([1.0, 2.5], abs=0.02)]        # pas le sentier OSM a cote
    assert check.drawn_spans(f, None) == []
    crossed = shapely.linestrings([(X0 + 1500, Y0), (X0 + 1520, Y0)])
    assert check.drawn_spans(f, crossed) == []      # sinon l'ecran annonce 0,0 km
    f["properties"]["drawn_km"] = 1.5
    assert control._drawn_text(None, f) == "Trace dessinée sur 1,5 km, non relevée sur le terrain."


def test_via_ferrata_grade_is_left_to_climbing():
    assert not check.beyond_grade("K2", T4) and check.beyond_grade("PD-", T4) and not check.beyond_grade("PD-", ALPINE)


def test_slope_above_a_tunnel_is_not_the_path():
    # sortie de l'Aiguille du Midi : la paroi au-dessus de la galerie passait pour le passage le plus dur
    def steep(a, b, on_trail=True):
        return {"from_km": a, "to_km": b, "length_m": 100, "max_deg": 78, "on_trail": on_trail, "very_steep": [], "heights_m": []}
    lines = [LineString([(X0, Y0), (X0 + 200, Y0)]), LineString([(X0 + 200, Y0), (X0 + 600, Y0)])]
    trails = gpd.GeoDataFrame({"tunnel": ["yes", None]}, geometry=lines, crs="EPSG:2154")
    f = _feature([0, 200, 600], steep_passages=[steep(0.05, 0.15), steep(0.3, 0.4), steep(0.06, 0.1, False)])
    with patch.object(check, "nearby_trails", return_value=trails):
        check.drop_tunnels(f)
    assert [(p["from_km"], p["on_trail"]) for p in f["properties"]["steep_passages"]] == [(0.3, True), (0.06, False)]
