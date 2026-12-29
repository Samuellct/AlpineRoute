# controle d'un trace fini contre le profil, d'ou qu'il vienne : reseau, trace GPX, pont, hors sentier
# tout se lit sur la geometrie, le moyen qui l'a produite n'a pas son mot a dire

import logging
import re

import numpy as np
import shapely

from alpineroute.config import (
    ENDPOINT_CLEAR_M, GLACIER_EDGE_M, GLACIER_TOUCH_M, JUNCTION_STEEP_MAX_M, STEEP_DEG, UNGRADED_STEEP_DEG,
)
from alpineroute.cost.glacier import load_glaciers
from alpineroute.cost.steep import passages_along, slope_limits
from alpineroute.dem.edition import sample_line
from alpineroute.routing.network import haversine_km
from alpineroute.routing.summary import STEP_M, nearby_trails, trail_speed
from alpineroute.utils import wgs84_to_l93

logger = logging.getLogger(__name__)

HARD_TRAIL_M = 5.0      # largeur d'un sentier alpin sur la grille


def to_l93(lonlat):
    c = np.array([p[:2] for p in lonlat], float)
    return np.c_[wgs84_to_l93(c[:, 0], c[:, 1])]


def around(points, radius=ENDPOINT_CLEAR_M):
    """Abords du depart et de l'arrivee [(lat, lon), ...] : on y est deja, rien n'y est compte."""
    return shapely.union_all(shapely.points(to_l93([p[::-1] for p in points]))).buffer(radius)


def _glaciers(xy):
    """Contours autour d'un trace L93. None = indisponibles."""
    (x0, y0), (x1, y1) = xy.min(axis=0) - 50, xy.max(axis=0) + 50
    try:
        return load_glaciers({"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1})
    except Exception as e:
        logger.warning("contours glaciaires indisponibles: %s", e)
        return None


def glacier_area(xy):
    """Glaciers autour d'un trace L93, en une geometrie. None = contours indisponibles."""
    gdf = _glaciers(xy)
    return None if gdf is None else shapely.union_all(gdf.geometry.values)


def _contour_years(xy, gdf):
    """[plus ancienne, plus recente] annee des contours traverses, None si aucune date."""
    col = next((c for c in ("date", "src_date") if c in gdf.columns), None)
    if col is None:
        return None
    on = gdf[gdf.geometry.intersects(shapely.linestrings(xy))]
    years = sorted(int(y) for y in on[col].astype(str).str[:4] if y.isdigit())
    return [years[0], years[-1]] if years else None


def _inside_m(xy, area):
    return float(shapely.intersection(shapely.linestrings(xy), area).length)


def measure(feature, area):
    """Distance et part de glacier sur la geometrie finale."""
    coords, props = feature["geometry"]["coordinates"], feature["properties"]
    props["distance_km"] = round(sum(haversine_km(a[1], a[0], b[1], b[0]) for a, b in zip(coords[:-1], coords[1:])), 2)
    if area is None:
        props["glacier_pct"] = None     # inconnu, surtout pas 0
        return
    xy = to_l93(coords)
    total = float(np.hypot(*np.diff(xy, axis=0).T).sum())
    props["glacier_pct"] = round(100 * _inside_m(xy, area) / total, 1) if total else 0


def glacier_beyond_m(xy, area, clear, edge=0.0):
    """Metres de glacier hors des abords du depart et de l'arrivee ; 0 sous la precision des contours.
    edge : bord ignore, pour un trace qui longe le glacier de cellule en cellule."""
    if area is None or area.is_empty:
        return 0.0
    m = _inside_m(xy, area.buffer(-edge).difference(clear) if edge else area.difference(clear))
    return m if m > GLACIER_TOUCH_M else 0.0


def set_reason(props, reason, km):
    found = [v for v in props.get("out_of_profile") or [] if v["reason"] != reason]
    props["out_of_profile"] = sorted(found + [{"reason": reason, "km": round(km, 2)}], key=lambda v: v["reason"])


def crossed_m(feature, area):
    return _inside_m(to_l93(feature["geometry"]["coordinates"]), area)


def control(feature, profile, clear, forbidden=None):
    """Mesure le trace et complete ses motifs hors profil. -> False si les contours glaciaires manquent."""
    xy = to_l93(feature["geometry"]["coordinates"])
    gdf = _glaciers(xy)
    area = None if gdf is None else shapely.union_all(gdf.geometry.values)
    props = feature["properties"]
    measure(feature, area)
    if area is not None and _inside_m(xy, area) > GLACIER_TOUCH_M:
        props["glacier_km"] = round(_inside_m(xy, area) / 1000, 2)
        props["glacier_years"] = _contour_years(xy, gdf)
    if profile is not None and not getattr(profile, "glacier", False):
        known = any(v["reason"] == "glacier" for v in props.get("out_of_profile") or [])
        m = glacier_beyond_m(xy, area, clear, edge=0 if known else GLACIER_EDGE_M)
        if m:
            set_reason(props, "glacier", m / 1000)
    if forbidden is not None:
        m = _inside_m(xy, forbidden)
        if m >= 1:
            set_reason(props, "zone", m / 1000)
    segs = props.get("sac_scale_segments")
    if segs is not None:
        props["ungraded_km"] = round(sum(s["to_km"] - s["from_km"] for s in segs if s.get("ungraded")), 2)
    return area is not None


def _sampled(xy):
    """Un point tous les 5 m. -> (abscisses, points)"""
    line = shapely.linestrings(xy)
    s = np.linspace(0, line.length, max(int(line.length / STEP_M), 1) + 1)
    return s, shapely.get_coordinates(shapely.line_interpolate_point(line, s))


def ungraded_steep_m(feature):
    """Metres sans cotation connue sur un versant raide."""
    segs = [s for s in feature["properties"].get("sac_scale_segments") or [] if s.get("ungraded")]
    if not segs:
        return 0.0
    s, pts = _sampled(to_l93(feature["geometry"]["coordinates"]))
    relief = sample_line(pts)
    if relief is None:
        return 0.0
    km = s / 1000
    on = np.any([(km >= g["from_km"]) & (km <= g["to_km"]) for g in segs], axis=0)
    return float((on & (np.nan_to_num(relief["slope"]) > UNGRADED_STEEP_DEG)).sum() * STEP_M)


def hard_trail_km(feature, max_grade):
    """Km sur un sentier plus difficile que le profil."""
    s, pts = _sampled(to_l93(feature["geometry"]["coordinates"]))
    trails = nearby_trails(pts)
    if trails is None or not len(trails):
        return 0.0
    hard = trails["trail_class"].isin([f"trail_t{g}" for g in range(max_grade + 1, 7)])
    on = (trail_speed(pts, trails[hard], HARD_TRAIL_M) > 0) & (trail_speed(pts, trails[~hard], HARD_TRAIL_M) == 0)
    return float(on.sum()) * STEP_M / 1000


# --- traces GPX ---

def _beyond_grade(grade, profile):
    """Cotation d'une trace au-dessus du profil ? Une cotation alpine (F, PD+...) l'est toujours en randonnee."""
    hiking = re.fullmatch(r"T([1-6])[+-]?", grade)
    if hiking:
        return int(hiking[1]) > getattr(profile, "max_grade", 4)
    return getattr(profile, "activity", "hiking") == "hiking"


def trace_check(gpx, profile, max_grade, clear, forbidden=None):
    """Trace GPX contre le profil, memes regles que le reseau et le hors sentier.
    -> {reasons: [{reason, km}], passages, unchecked: [motif]}"""
    parts = gpx.get("parts") or []
    xy = to_l93([(lon, lat) for lat, lon, *_ in gpx["gpx_coords"]])
    found, unchecked = {}, []

    def add(reason, parts):
        km = sum(p["to_km"] - p["from_km"] for p in parts)
        if km:
            found[reason] = km

    s, pts = _sampled(xy)
    relief = sample_line(pts)
    slope = np.full(len(s), np.nan) if relief is None else relief["slope"]
    trails = nearby_trails(pts)
    if trails is None:
        on_trail = np.zeros(len(s), bool)
    else:
        hard = [f"trail_t{g}" for g in range((max_grade or 6) + 1, 7)]
        on_trail = trail_speed(pts, trails[~trails["trail_class"].isin(hard)]) > 0
    passages = passages_along(s / 1000, np.nan_to_num(slope), STEEP_DEG, on_trail)
    if forbidden is not None:
        found["zone"] = _inside_m(xy, forbidden) / 1000
    if profile is None:
        return {"reasons": [{"reason": k, "km": round(v, 2)} for k, v in found.items() if v],
                "passages": passages, "unchecked": []}

    add("grade", [p for p in parts if p["grade"] and _beyond_grade(p["grade"], profile)])
    if not getattr(profile, "climbing", False):
        add("via_ferrata", [p for p in parts if p["segment_type"] == "via_ferrata"])
    if not getattr(profile, "glacier", False):
        area = glacier_area(xy)
        if area is None:
            unchecked.append("glacier")
        found["glacier"] = glacier_beyond_m(xy, area, clear) / 1000
    beyond = float((~on_trail & (np.nan_to_num(slope) > slope_limits(profile)[1])).sum()) * STEP_M
    if beyond > JUNCTION_STEEP_MAX_M:
        found["slope"] = beyond / 1000
    if np.isnan(slope).sum() * STEP_M > JUNCTION_STEEP_MAX_M:
        unchecked.append("slope")
    return {"reasons": [{"reason": k, "km": round(v, 2)} for k, v in sorted(found.items()) if v],
            "passages": passages, "unchecked": unchecked}
