# fichier GPX : un trkseg par troncon, coupe sans trou, tout ce que l'app a dit y est
import json
import os
import re

import gpxpy
import pytest

from alpineroute import gpx_export
from alpineroute.utils import l93_to_wgs84


def _seg(a, b, **kw):
    return {"from_km": a, "to_km": b, "length_m": round(1000 * (b - a)), "kind": "trail", "source": "osm", "grade": "T3", "glacier": False,
            "relief": "lidar_1m", "snow_likely": False, "objective_hazards": "not_assessed", **kw}


def _route(segments=None, **props):
    xs = [0, 100, 250, 400, 1000]
    coords = [[*(float(v) for v in l93_to_wgs84(1_000_000 + x, 6_540_000)), 2000.0 + x] for x in xs]
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {"rank": 1, "distance_km": 1.0, "dplus_m": 1000, "dminus_m": 0, "n_points": 5, "segments": segments or [], **props}}


PARTS = [_seg(0, 0.3), _seg(0.3, 0.6, kind="offtrail", source="computed", grade=None, glacier=True, objective_hazards="not_assessed"),
         _seg(0.6, 1.0, kind="gpx", source="library", grade="PD-", snow_likely=True)]


def test_one_track_segment_per_part():
    text = gpx_export.to_gpx(_route(PARTS), "Essai")
    segs = gpxpy.parse(text).tracks[0].segments
    assert len(segs) == 3
    for a, b in zip(segs[:-1], segs[1:]):       # memes bornes : ni trou, ni trait en plus
        assert (a.points[-1].latitude, a.points[-1].longitude) == (b.points[0].latitude, b.points[0].longitude)
    assert segs[0].points[-1].elevation == pytest.approx(2300, abs=2)
    said = [{e.tag.split("}")[1]: e.text for e in s.extensions} for s in segs]
    assert {x["hazards"] for x in said} == {"not_assessed"}
    assert said[0]["name"] == "Sentier T3 (OSM)" and said[0]["source"] == "osm" and said[0]["grade"] == "T3"
    assert said[1]["name"] == "Hors sentier (calculé), glacier" and "grade" not in said[1]
    assert said[2]["name"] == "Trace GPX PD- (bibliothèque), neige probable"
    assert not re.search("confiance|confidence|optimal|fiable", text, re.I)


def test_header_says_what_the_app_said():
    validity = {"profile": {"activity": "hiking", "max_grade": 2, "glacier": False, "climbing": False}, "month": 7,
                "relief": {"dates": ["2025-03-26", "2026-04-28"]}, "osm_date": "2026-12-23", "glaciers": [{"source": "x", "dates": ["2020-07-06", "2024-08-01"]}]}
    f = _route(PARTS, validity=validity, out_of_profile=[{"reason": "glacier", "km": 1}, {"reason": "zone", "km": 0.1}],
               warnings=[{"code": "snow_possible", "message": "Neige <probable>."}], gpx_sources=["mont-blanc/domes_de_miage_integrale.gpx"])
    text = gpx_export.to_gpx(f, "A & B", [{"code": "no_route_in_profile", "message": "autre"}, {"code": "x", "message": "Relief 30 m."}], stale=True)
    gpx = gpxpy.parse(text)
    d = gpx.tracks[0].description
    assert gpx.tracks[0].name == gpx.name == "HORS PROFIL - A & B" and d == gpx.description
    with open(os.path.join(os.path.dirname(__file__), "../../../frontend/src/locales/fr.more.json"), encoding="utf-8") as fh:
        assert d.startswith("Dangers non évalués. " + json.load(fh)["consent.text"])        # meme phrase qu'a l'ecran
    for part in ("HORS PROFIL : glacier, zone interdite.", "Réglages modifiés", "Neige <probable>.", "Relief 30 m.", "Profil : randonnée, T2 au plus, sans glacier",
                 "relief 2025-03-26 à 2026-04-28, sentiers 2026-12-23, glaciers 2020 à 2024", "km 0,30 à 0,60 : Hors sentier", "OpenStreetMap (ODbL)", "CC-BY-SA-4.0"):
        assert part in d, part
    assert "autre" not in d.replace("autres", "") and "odbl" in gpx.copyright_license


def test_settings_and_conditions_are_written():
    profile = {"activity": "alpinism", "max_grade": 5, "glacier": True, "climbing": True, "max_slope_deg": 45, "max_step_m": 30, "avoid_glacier": False, "pace": 1.25}
    validity = {"profile": profile, "month": 7, "date": "2026-07-26", "conditions": "snowy"}
    parts = [_seg(0, 1, snow_likely=True, snow_seen="snow")]
    text = gpx_export.to_gpx(_route(parts, validity=validity, snow_image={"days": ["2026-07-24"]}), "x")
    for said in ("Copernicus Sentinel", "pente de 45° au plus", "ressauts de 30 m au plus", "glacier non évité", "allure x 1,25", "Sortie le 26/07/2026, terrain : névés.", "neige vue par satellite"):
        assert said in text, said
    del profile["avoid_glacier"]
    assert "glacier évité si possible" in gpx_export.to_gpx(_route(parts, validity=validity), "x")


def test_snowy_ground_says_summer_figures():
    url = "https://meteofrance.com/x"
    d = gpxpy.parse(gpx_export.to_gpx(_route([_seg(0, 1, snow_likely=True)], avalanche_bulletin=url), "x")).description
    assert "Cotations et durée d'été. Risque d'avalanche non évalué.\nBulletin d'avalanche : " + url in d
    assert "avalanche" not in gpxpy.parse(gpx_export.to_gpx(_route([_seg(0, 1)]), "x")).description


def test_route_from_before_the_parts_still_exports():
    f = _route()
    f["geometry"]["coordinates"][1][2] = None
    segs = gpxpy.parse(gpx_export.to_gpx(f, "x")).tracks[0].segments
    assert len(segs) == 1 and len(segs[0].points) == 5 and segs[0].points[1].elevation is None
