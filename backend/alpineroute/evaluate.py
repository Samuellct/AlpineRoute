# une ligne fournie (GPX ou GeoJSON) relue comme un itineraire de l'app : troncons, motifs, avertissements
# sa geometrie n'est jamais recalculee

import gpxpy
import numpy as np

from alpineroute.calc_scope import calc_scope
from alpineroute.config import VALID_LAT_RANGE, VALID_LON_RANGE
from alpineroute.routing import check, segments
from alpineroute.routing.profile import MAX_GRADE, max_difficulty
from alpineroute.stages.context import Ctx, ProgressReporter
from alpineroute.stages.control import _measure, _route_warnings, _summarize
from alpineroute.utils import haversine_km

STEP_KM = 0.01          # origine lue tous les 10 m sur une copie de la ligne


def read_gpx(text):
    """-> [(points [[lon, lat, alt]], date du releve ou None)], un par segment. ValueError si illisible"""
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError("fichier GPX refusé")
    try:
        gpx = gpxpy.parse(text)
    except (gpxpy.gpx.GPXException, ValueError) as e:
        raise ValueError("fichier GPX illisible") from e
    lines = [seg.points for track in gpx.tracks for seg in track.segments] or [r.points for r in gpx.routes]
    out = []
    for pts in lines:
        if len(pts) > 1:
            day = next((p.time.date().isoformat() for p in pts if getattr(p, "time", None)), None)
            out.append(([[p.longitude, p.latitude, p.elevation] for p in pts], day))
    if not out:
        raise ValueError("fichier GPX sans tracé")
    return out


def _check(coords):
    (x0, x1), (y0, y1) = VALID_LON_RANGE, VALID_LAT_RANGE
    if not all(x0 <= c[0] <= x1 and y0 <= c[1] <= y1 for c in coords):
        raise ValueError("tracé hors des Alpes et de la France")
    if sum(haversine_km(a[1], a[0], b[1], b[0]) for a, b in zip(coords[:-1], coords[1:])) < STEP_KM:
        raise ValueError("tracé trop court")


def _dense(coords):
    """Meme ligne avec un point tous les 10 m au plus : l'origine change entre deux points eloignes."""
    out = [coords[0]]
    for a, b in zip(coords[:-1], coords[1:]):
        n = int(haversine_km(a[1], a[0], b[1], b[0]) / STEP_KM) + 1
        z = [np.nan if len(p) < 3 or p[2] is None else p[2] for p in (a, b)]
        for t in np.arange(1, n + 1) / n:
            h = z[0] + t * (z[1] - z[0])
            out.append([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), None if np.isnan(h) else float(h)])
    return out


def _one(ctx, coords, day):
    dense = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": _dense(coords)},
             "properties": {"distance_km": 0, "dplus_m": 0, "dminus_m": 0}}
    props = dense["properties"]
    props["origins"] = segments.origins_under(dense)
    _measure(ctx, [dense])
    if ctx.max_diff < MAX_GRADE and (km := check.hard_trail_km(dense, ctx.max_diff)) * 1000 > check.MENTION_M:
        check.set_reason(props, "grade", km)
    _summarize(ctx, {"route": dense})
    segments.describe(dense, ctx.profile, ctx.req.month, provided={"date": day}, trip_day=ctx.req.date,
                      conditions=ctx.req.conditions)
    ungraded = sum(s["length_m"] for s in props["segments"] if s["kind"] == "trail" and s["grade"] is None)
    props["ungraded_km"] = round(ungraded / 1000, 2)
    _route_warnings(ctx, {"route": dense})
    props.pop("origins")
    props["n_points"] = len(coords)
    return {**dense, "geometry": {"type": "LineString", "coordinates": coords}}


def evaluate(req):
    """req : LineRequest. -> {routes, validity, degraded_layers}"""
    lines = read_gpx(req.gpx) if req.gpx is not None else [(req.line.coordinates, req.observed and req.observed.isoformat())]
    for coords, _ in lines:
        _check(coords)
    routes, degraded = [], []
    with calc_scope():
        for i, (coords, day) in enumerate(lines):
            ctx = Ctx(req=req, start=(coords[0][1], coords[0][0]), end=(coords[-1][1], coords[-1][0]), profile=req.profile,
                      max_diff=max_difficulty(req.profile), progress=ProgressReporter())
            feature = _one(ctx, coords, day)
            feature["properties"]["rank"] = i + 1
            routes.append(feature)
            degraded += [d for d in ctx.degraded if d not in degraded]
        validity = segments.validity(ctx)
    return {"routes": routes, "degraded_layers": degraded, "validity": validity}
