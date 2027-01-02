# controle d'un trace fini contre le profil, d'ou qu'il vienne : reseau, trace GPX, pont, hors sentier
# tout se lit sur la geometrie, le moyen qui l'a produite n'a pas son mot a dire

import logging
import re

import numpy as np
import shapely
from shapely.ops import substring

from alpineroute.config import (
    BEYOND_CLIMB_RUN_M, BEYOND_RUN_M, CLIFF_DEG, CLIMB_DEG, CLIFF_RUN_M, GPX_DRAWN_M, OFFTRAIL_TOUCH_M, ENDPOINT_CLEAR_M, GLACIER_EDGE_M, GLACIER_TOUCH_M, JUNCTION_STEEP_MAX_M, STEEP_DEG, UNGRADED_STEEP_DEG,
)
from alpineroute.cost.glacier import load_glaciers
from alpineroute.cost.protected import forbidden_for, load_areas, unknown_at
from alpineroute.cost.steep import passages_along, runs, slope_limits, step_height
from alpineroute.cost.trails import in_tunnel
from alpineroute.dem.edition import sample_line
from alpineroute.routing.summary import STEP_M, TRAIL_SNAP_M, nearby_trails, trail_speed
from alpineroute.utils import haversine_km, wgs84_to_l93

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


def told_km(km):
    """Longueur annoncee d'un motif : 10 m au moins, jamais 0."""
    return max(round(km, 2), 0.01)


def set_reason(props, reason, km):
    found = [v for v in props.get("out_of_profile") or [] if v["reason"] != reason]
    props["out_of_profile"] = sorted(found + [{"reason": reason, "km": told_km(km)}], key=lambda v: v["reason"])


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


MENTION_M = 10.0        # plus court, on n'en parle pas
DRAWN_MIN_M = 50.0      # une trace dessinee juste croisee n'est pas suivie


def _off_trail(feature, xy, pts, s):
    """-> (hors sentier, sur une trace GPX) par point, d'apres l'origine de chaque troncon. Une trace GPX compte hors sentier la ou aucun
    sentier OSM ne passe."""
    origins = feature["properties"].get("origins") or []
    if len(origins) != len(xy):
        logger.warning("origines absentes ou decalees (%d pour %d points) : tout compte hors sentier", len(origins), len(xy))
        origins = ["gpx"] * len(xy)
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    kind = np.array(origins, dtype=object)[np.clip(np.searchsorted(at, s - 1e-6), 0, len(xy) - 1)]
    off, gpx = kind == "offtrail", kind == "gpx"
    if gpx.any():
        trails = nearby_trails(pts)
        off |= gpx if trails is None else gpx & (trail_speed(pts, trails, TRAIL_SNAP_M) == 0)
    return off, gpx


def off_trail_limits(feature, profile, coarse_outside=False):
    """Hors sentier sur relief a 30 m, et en espace protege : mesure, et motif hors profil au-dela du tolere.
    coarse_outside : hors de l'edition, le calcul s'est fait sur Copernicus."""
    xy, props = to_l93(feature["geometry"]["coordinates"]), feature["properties"]
    s, pts = _sampled(xy)
    if (m := float(unknown_at(pts).sum()) * STEP_M) >= MENTION_M:
        props["protected_unknown_km"] = round(m / 1000, 2)
    relief = sample_line(pts)
    if relief is None:
        coarse = np.full(len(s), coarse_outside)
    else:
        coarse = relief.get("coarse", np.zeros(len(s), bool)) | (np.isnan(relief["dem"]) & coarse_outside)
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    areas = load_areas({"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1})
    if not coarse.any() and (areas is None or not len(areas)):
        return
    off, gpx = _off_trail(feature, xy, pts, s)
    if (m := float(coarse.sum()) * STEP_M) > OFFTRAIL_TOUCH_M:
        props["coarse_km"] = round(m / 1000, 2)
    # une trace GPX suit un passage connu : seule la pente choisie par le calcul est en cause
    m = float((off & coarse & ~gpx).sum()) * STEP_M
    if m >= MENTION_M:
        props["unverified_km"] = round(m / 1000, 2)
        props["coarse_km"] = max(props.get("coarse_km", 0), props["unverified_km"])
    if m > OFFTRAIL_TOUCH_M:
        set_reason(props, "unverified_slope", m / 1000)
    if areas is None:
        return
    found, shut = [], np.zeros(len(s), bool)
    for a in areas.itertuples():
        here = off & shapely.contains_xy(a.geometry, pts[:, 0], pts[:, 1])
        m = float(here.sum()) * STEP_M
        if m < MENTION_M:
            continue
        no = forbidden_for(a.rule, profile)
        if no:
            shut |= here
        found.append({"name": a.name, "km": round(m / 1000, 2), "rule": a.rule, "forbidden": no,
                      "act": a.act, "date": str(a.date)[:10], "url": a.url})
    if found:
        props["protected_areas"] = found
    if (m := float(shut.sum()) * STEP_M) > OFFTRAIL_TOUCH_M:
        set_reason(props, "protected", m / 1000)


def climb_m(line):
    """Metres d'un trace [[lon, lat, z], ...] qui grimpent loin de tout sentier, sur la pente lissee de l'edition."""
    pts = _sampled(to_l93(line))[1]
    relief = sample_line(pts)
    if relief is None:
        return 0.0
    steep = np.nan_to_num(relief["slope"]) > CLIMB_DEG
    trails = nearby_trails(pts) if steep.any() else None
    if trails is not None:
        steep &= trail_speed(pts, trails, TRAIL_SNAP_M) == 0
    return float(steep.sum()) * STEP_M


def drop_tunnels(feature):
    """Passages raides d'un sentier en tunnel : c'est la paroi au-dessus que lit le relief. Sortie de l'Aiguille du Midi."""
    steep = feature["properties"].get("steep_passages")
    if not steep or not any(p["on_trail"] for p in steep):
        return
    xy = to_l93(feature["geometry"]["coordinates"])
    trails = nearby_trails(xy)
    if trails is None or "tunnel" not in trails.columns or not (under := in_tunnel(trails)).any():
        return
    line = shapely.linestrings(xy)
    dig, open_air = (shapely.union_all(trails.geometry.values[m]) for m in (under, ~under))

    def hidden(p):
        pts = shapely.line_interpolate_point(line, np.linspace(1000 * p["from_km"], 1000 * p["to_km"], 9))
        d = shapely.distance(pts, dig)
        return ((d <= TRAIL_SNAP_M) & ~(shapely.distance(pts, open_air) < d)).mean() > 0.5
    feature["properties"]["steep_passages"] = [p for p in steep if not (p["on_trail"] and hidden(p))]


SLOPE_H_M = 3.0         # pente lue sur 6 m, pas au metre pres : un bloc n'est pas une barre


def too_steep(feature, profile):
    """Hors sentier plus raide que le profil, releve metre par metre sur le trace fini : mesure, et motif hors profil
    au-dela de ce que tolere le banc."""
    props = feature["properties"]
    origins = props.get("origins") or []
    xy = to_l93(feature["geometry"]["coordinates"])
    if profile is None or len(origins) != len(xy) or "offtrail" not in origins:
        return
    line = shapely.linestrings(xy)
    s = np.r_[np.arange(0, line.length, 1.0), line.length]
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    off = np.array([o == "offtrail" for o in origins])[np.clip(np.searchsorted(at, s - 1e-6), 0, len(xy) - 1)]
    pts = shapely.get_coordinates(shapely.line_interpolate_point(line, s[off]))
    h = SLOPE_H_M
    relief = sample_line(np.vstack([pts + d for d in ((h, 0), (-h, 0), (0, h), (0, -h))]), ("dem",)) if len(pts) else None
    if relief is None:
        return
    e, w, n, b = relief["dem"].reshape(4, -1)
    slope = np.zeros(len(s))
    slope[off] = np.nan_to_num(np.degrees(np.arctan(np.hypot(e - w, n - b) / (2 * h))))
    # Copernicus gomme les barres et en invente d'autres : ce terrain a son propre motif
    slope[off] = np.where(relief["coarse"].reshape(4, -1).any(axis=0), 0, slope[off])
    free, limit = slope_limits(profile)

    def lengths(flag):
        return [float(s[min(j, len(s) - 1)] - s[i]) for i, j in runs(flag)]
    beyond = lengths(slope > free)
    if sum(beyond) < 1:
        return
    props["too_steep"] = {"length_m": round(sum(beyond)), "longest_m": round(max(beyond)), "max_deg": round(float(slope.max()))}
    # en alpinisme un ressaut court et raide fait partie du profil : signale, pas refuse
    wall = profile.activity != "alpinism" and max(lengths(slope >= CLIFF_DEG), default=0) >= CLIFF_RUN_M
    if wall or max(beyond) > _step_run_m(profile, free, limit):
        set_reason(props, "slope", sum(beyond) / 1000)


def _step_run_m(profile, free, limit):
    """Longueur d'affilee toleree au-dela de la pente libre : celle d'un ressaut a cette pente, s'il en a demande un."""
    if limit <= free:
        return BEYOND_RUN_M
    if getattr(profile, "max_step_m", None) is None and getattr(profile, "max_slope_deg", None) is None:
        return BEYOND_CLIMB_RUN_M
    return max(step_height(profile) / np.tan(np.radians(free)), BEYOND_RUN_M)


def drawn_spans(feature, drawn):
    """[[de, a]] en km : parties qui suivent une trace dessinee et pas relevee."""
    props = feature["properties"]
    xy = to_l93(feature["geometry"]["coordinates"])
    origins = props.get("origins") or []
    if drawn is None or len(origins) != len(xy):
        return []
    s, pts = _sampled(xy)
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    kind = np.array(origins, dtype=object)[np.clip(np.searchsorted(at, s - 1e-6), 0, len(xy) - 1)]
    on = np.isin(kind, ("gpx", "via_ferrata")) & shapely.dwithin(shapely.points(pts), drawn, GPX_DRAWN_M)
    spans = []
    for a, b in runs(on):
        a, b = s[a], s[min(b, len(s) - 1)]
        if spans and a - spans[-1][1] < MENTION_M:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    return [[round(a / 1000, 3), round(b / 1000, 3)] for a, b in spans if b - a >= DRAWN_MIN_M]


def drawn_on_ice(feature, drawn):
    """Le trace suit-il une trace dessinee sur un glacier ? Contours indisponibles : on suppose que oui."""
    spans = drawn_spans(feature, drawn)
    if not spans:
        return False
    xy = to_l93(feature["geometry"]["coordinates"])
    area = glacier_area(xy)
    if area is None:
        return True
    line = shapely.linestrings(xy)
    return sum(shapely.intersection(substring(line, 1000 * a, 1000 * b), area).length for a, b in spans) >= DRAWN_MIN_M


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


HARD_MIN_M = 50.0       # sentier croise ou touche au passage : on n'en parle pas


def too_hard(feature, max_grade):
    """Motif de cotation lu sur la couche des sentiers, quel que soit le moyen qui a produit le trace."""
    if not max_grade or max_grade >= 6:
        return
    km = hard_trail_km(feature, max_grade)
    if 1000 * km >= HARD_MIN_M:
        set_reason(feature["properties"], "grade", km)


# --- traces GPX ---

def beyond_grade(grade, profile):
    """Cotation d'une trace au-dessus du profil ? Une cotation alpine (F, PD+...) l'est toujours en randonnee."""
    hiking = re.fullmatch(r"T([1-6])[+-]?", grade)
    if hiking:
        return int(hiking[1]) > getattr(profile, "max_grade", 4)
    if re.fullmatch(r"K[1-6]", grade):
        return False        # via ferrata : c'est l'escalade du profil qui decide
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
    if relief is not None and "coarse" in relief:
        slope = np.where(relief["coarse"], np.nan, slope)       # Copernicus : pente non controlee
    trails = nearby_trails(pts)
    if trails is None:
        on_trail = np.zeros(len(s), bool)
    else:
        hard = [f"trail_t{g}" for g in range((max_grade or 6) + 1, 7)]
        on_trail = trail_speed(pts, trails[~trails["trail_class"].isin(hard)]) > 0
    passages = passages_along(s / 1000, np.nan_to_num(slope), STEEP_DEG, on_trail,
                              np.full(len(s), np.nan) if relief is None else relief.get("dem", np.full(len(s), np.nan)))
    if forbidden is not None:
        found["zone"] = _inside_m(xy, forbidden) / 1000
    if profile is None:
        return {"reasons": [{"reason": k, "km": told_km(v)} for k, v in found.items() if v],
                "passages": passages, "unchecked": []}

    add("grade", [p for p in parts if p["grade"] and beyond_grade(p["grade"], profile)])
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
    return {"reasons": [{"reason": k, "km": told_km(v)} for k, v in sorted(found.items()) if v],
            "passages": passages, "unchecked": unchecked}
