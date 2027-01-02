# troncons types : nature, cotation, dangers non evalues, neige, relief ; et une ligne fournie relue sans etre changee
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pytest
from rasterio.transform import from_origin
import shapely
from shapely.geometry import LineString, box

from alpineroute import evaluate
from alpineroute.api.models import HikerProfile, LineRequest
from alpineroute.snow import observed, scenes
from alpineroute.routing import check, segments, summary
from alpineroute.utils import l93_to_wgs84

X0, Y0 = 1_000_000, 6_540_000
T2 = HikerProfile()


def _ll(x, y=0):
    lon, lat = l93_to_wgs84(X0 + x, Y0 + y)
    return [float(lon), float(lat), 2000.0]


def _feature(xs, origins):
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [_ll(x) for x in xs]},
            "properties": {"origins": origins, "distance_km": (xs[-1] - xs[0]) / 1000, "dplus_m": 0, "dminus_m": 0}}


def _ground(cliff=None, coarse=None, hole=None, z=2000.0, steep=None):
    """Relief plat, avec au besoin une barre au nord, du relief a 30 m ou un vide entre deux abscisses."""
    def sample(xy, names=None):
        x, y = xy[:, 0] - X0, xy[:, 1] - Y0
        out = {"dem": np.full(len(xy), z), "slope": np.full(len(xy), 10.0), "aspect": np.zeros(len(xy)),
               "roughness": np.zeros(len(xy)), "coarse": np.zeros(len(xy), bool)}
        def within(span):
            return (x >= span[0]) & (x <= span[1])
        if cliff:
            wall = within(cliff) & (y > 25)
            out["slope"][wall], out["dem"][wall] = 70, z + 60
        if steep:
            out["slope"][within(steep)] = 50
        if coarse:
            out["coarse"] = within(coarse)
        if hole:
            for n in ("dem", "slope"):
                out[n][within(hole)] = np.nan
        return out
    return sample


def _ice(spans=()):
    return gpd.GeoDataFrame({"date": ["2024-08-01"] * len(spans)}, geometry=[box(X0 + a, Y0 - 500, X0 + b, Y0 + 500) for a, b in spans], crs=2154)


def _trails(rows):
    if rows is None:
        return None
    return gpd.GeoDataFrame({"trail_class": [r[0] for r in rows]}, geometry=[LineString([(X0 + r[1], Y0), (X0 + r[2], Y0)]) for r in rows], crs=2154)


@pytest.fixture
def world():
    def make(ground=None, ice=(), trails=(), library=()):
        ground = ground or _ground()
        lib = segments.Library(None, [e for e, *_ in library],
                               np.array([shapely.linestrings([(X0 + a, Y0), (X0 + b, Y0)]) for _, a, b in library], dtype=object))
        return (patch.multiple(segments, sample_line=ground, nearby_trails=lambda p: _trails(trails), _library=lambda: lib,
                               component=lambda n: {"osm": {"date_osm": "2026-12-23T21:21:27Z"}}.get(n)),
                patch.multiple(check, sample_line=ground, _glaciers=lambda xy: None if ice is None else _ice(ice),
                               nearby_trails=lambda p: _trails(trails)),
                patch.multiple(summary, sample_line=ground, nearby_trails=lambda p: _trails(trails)))
    return make


def _run(patches, feature, month=7, profile=T2, **kw):
    a, b, c = patches
    with a, b, c:
        return segments.describe(feature, profile, month, **kw)


def test_each_part_says_where_it_comes_from(world):
    trace = {"gpx_file": "x/y.gpx", "grade": "PD-", "origin": "drawn", "added": "2026-03-13"}
    f = _feature([0, 300, 600, 900], ["osm_t3", "osm_t3", "gpx", "offtrail"])
    segs = _run(world(library=[(trace, 300, 600)]), f)
    assert [(s["kind"], s["source"], s["grade"]) for s in segs] == [
        ("trail", "osm", "T3"), ("gpx", "library", "PD-"), ("offtrail", "computed", None)]
    assert segs[1]["trace"]["origin"] == "drawn" and segs[1]["observed"] is None
    assert segs[0]["observed"] == "2026-12-23" and "observed" not in segs[2]
    assert [s["from_km"] for s in segs[1:]] == [s["to_km"] for s in segs[:-1]]      # bout a bout
    assert segs[-1]["to_km"] == pytest.approx(0.9, abs=0.002)


def test_no_part_reads_as_free_of_danger(world):
    f = _feature([0, 1000], ["osm", "osm"])
    segs = _run(world(ice=[(800, 1000)]), f)
    assert [(s["objective_hazards"], s["glacier"]) for s in segs] == [("not_assessed", False), ("not_assessed", True)]
    assert segs[-1]["glacier_years"] == [2024, 2024]


@pytest.mark.parametrize("ground, relief", [(_ground(coarse=(500, 1000)), "copernicus_30m"), (_ground(hole=(500, 1000)), "none")])
def test_weak_relief_is_typed_and_flagged(world, ground, relief):
    segs = _run(world(ground), _feature([0, 1000], ["osm", "osm"]))
    assert segs[-1]["relief"] == relief and segs[-1]["max_slope_deg"] is None
    assert segs[-1]["objective_hazards"] == "not_assessed" and segs[0]["relief"] == "lidar_1m"


def test_no_outlines_means_unknown(world):
    segs = _run(world(ice=None), _feature([0, 200], ["osm", "osm"]))
    assert segs[0]["glacier"] is None and segs[0]["objective_hazards"] == "not_assessed"


def test_beyond_profile_only_off_trail(world):
    segs = _run(world(_ground(steep=(0, 600))), _feature([0, 300, 600], ["osm_t2", "osm_t2", "offtrail"]))
    assert segs[0]["beyond_profile_m"] is None and segs[-1]["beyond_profile_m"] == pytest.approx(300, abs=10)


def test_snow_depends_on_month_and_altitude(world):
    f = _feature([0, 200], ["osm", "osm"])
    assert _run(world(_ground(z=1500.0)), f, month=1)[0]["snow_likely"]
    assert not _run(world(_ground(z=1500.0)), f, month=8)[0]["snow_likely"]


@pytest.mark.parametrize("month, z, link", [(1, 1200.0, True), (8, 1200.0, False), (8, 3000.0, False)])
def test_bulletin_is_linked_on_winter_snow_only(world, month, z, link):
    f = _feature([0, 200], ["osm", "osm"])
    _run(world(_ground(z=z)), f, month=month)
    assert ("risques-avalanche" in (f["properties"].get("avalanche_bulletin") or "")) is link


def test_what_the_walker_says_moves_the_snow(world):
    f = _feature([0, 1000], ["osm", "osm"])
    at = world(_ground(z=2500.0), ice=[(500, 1000)])
    assert not any(s["snow_likely"] for s in _run(at, f))
    assert all(s["snow_likely"] for s in _run(at, f, conditions="snowy"))        # seuil de juin
    high = world(_ground(z=3000.0), ice=[(500, 1000)])
    assert [s["snow_likely"] for s in _run(high, f, conditions="dry")] == [False, True]      # le glacier reste
    assert all(s["snow_likely"] for s in _run(world(_ground(z=3000.0), ice=None), f, conditions="dry"))


@pytest.mark.parametrize("age", [3, 13])
def test_image_adds_to_the_rule_and_never_erases(world, tmp_path, age):
    """Image : neige sur 400 m, sol nu sur 300 m, masque sur le reste."""
    trip = date(2026, 7, 20)
    row = np.zeros((10, 50), np.uint8)
    row[:, :20], row[:, 20:35] = scenes.SNOW, scenes.BARE
    scenes.save(trip - timedelta(days=age), row, from_origin(X0, Y0 + 100, 20, 20), str(tmp_path))
    f = _feature([0, 1000], ["osm", "osm"])
    with patch.object(observed, "stored", lambda folder=None: scenes.stored(str(tmp_path))):
        high = _run(world(_ground(z=3000.0)), f, trip_day=trip)
        low = _run(world(_ground(z=2000.0)), f, trip_day=trip)
        late = _run(world(_ground(z=3000.0)), f, trip_day=trip + timedelta(days=30))
    flagged = [(s["from_km"], s["snow_likely"], s["snow_seen"]) for s in high]
    assert flagged[0] == (0, True, "snow") and high[0]["snow_day"] == str(trip - timedelta(days=age))
    assert all(s["snow_likely"] for s in high) and (low[0]["snow_likely"], low[-1]["snow_likely"]) == (True, False)
    assert "snow_seen" not in late[0]


GPX = """<gpx version="1.1" creator="t" xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>{}</trkseg></trk></gpx>"""


def _gpx(xs):
    return GPX.format("".join(f'<trkpt lat="{_ll(x)[1]}" lon="{_ll(x)[0]}"><ele>1234</ele><time>2024-08-0{i + 1}T08:00:00Z</time></trkpt>'
                              for i, x in enumerate(xs)))


def test_given_gpx_comes_back_typed_and_unchanged(world):
    a, b, c = world(trails=[("trail_t3", 0, 400)])
    with a, b, c, patch.object(evaluate, "_measure", lambda ctx, fs: None), patch.object(evaluate, "_summarize", lambda *x: None):
        out = evaluate.evaluate(LineRequest(gpx=_gpx([0, 390, 1000]), profile=T2))
    f = out["routes"][0]
    assert [p[2] for p in f["geometry"]["coordinates"]] == [1234, 1234, 1234]
    segs = f["properties"]["segments"]
    assert [(s["kind"], s["grade"], s["source"], s["observed"]) for s in segs] == [
        ("trail", "T3", "provided", "2024-08-01"), ("offtrail", None, "provided", "2024-08-01")]
    assert segs[0]["to_km"] == pytest.approx(0.4, abs=0.03)
    assert "grade" in [r["reason"] for r in f["properties"]["out_of_profile"]]      # T3 pour un profil T2


@pytest.mark.parametrize("text", ["", "<gpx/>", "pas du xml", '<!DOCTYPE x [<!ENTITY a "b">]><gpx/>'])
def test_bad_gpx_is_refused(text):
    with pytest.raises(ValueError):
        evaluate.read_gpx(text)


def _steep_route(profile, length, deg):
    """Plan incline de deg sur length m, hors sentier."""
    def sample(xy, names=None):
        x = xy[:, 0] - X0
        return {"dem": 1000 + np.tan(np.radians(deg)) * np.clip(x - 100, 0, length), "coarse": np.zeros(len(xy), bool)}
    f = _feature([0, 100, 100 + length, 400], ["offtrail"] * 4)
    with patch.object(check, "sample_line", sample):
        check.too_steep(f, profile)
    return f["properties"]


def test_too_steep_is_always_told_and_refused_past_the_limit():
    p = _steep_route(T2, 14, 40)
    assert p["too_steep"]["max_deg"] == 40 and not p.get("out_of_profile")
    assert [r["reason"] for r in _steep_route(T2, 40, 40)["out_of_profile"]] == ["slope"]
    assert "too_steep" not in _steep_route(T2, 40, 25)


def test_short_wall_is_for_climbers_only():
    alpine = HikerProfile(activity="alpinism", max_grade=6, glacier=True, climbing=True)
    p = _steep_route(alpine, 14, 70)
    assert p["too_steep"]["max_deg"] == 70 and not p.get("out_of_profile")
    assert _steep_route(alpine, 60, 70)["out_of_profile"]
    assert _steep_route(HikerProfile(climbing=True), 14, 70)["out_of_profile"]


def test_asked_step_is_allowed_up_to_its_length():
    asked = HikerProfile(activity="alpinism", max_grade=6, glacier=True, climbing=True, max_slope_deg=45, max_step_m=30)
    assert not _steep_route(asked, 25, 50).get("out_of_profile")      # 30 m de haut a 50 deg
    assert _steep_route(asked, 40, 50)["out_of_profile"]
    assert _steep_route(asked.model_copy(update={"max_step_m": 0}), 30, 50)["out_of_profile"]


def test_route_keeps_what_it_rests_on():
    ctx = SimpleNamespace(profile=T2, req=SimpleNamespace(month=7, date=None, conditions="dry"))
    v = segments.validity(ctx)
    assert v["month"] == 7 and v["conditions"] == "dry" and v["date"] is None and v["profile"]["max_grade"] == 2 and set(v) >= {"edition", "relief", "osm_date", "glaciers", "elevation_source"}
