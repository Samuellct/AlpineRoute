# troncons types d'une ligne finie, calculee ou fournie : d'ou elle vient, sa difficulte, le terrain dessous et ce qu'on ne sait pas
# tout se lit sur la geometrie tous les 5 m, rien n'est recalcule

import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
import shapely
from shapely.ops import substring

from alpineroute.alpine.index import load_index
from alpineroute.alpine.routes import gpx_path, load_gpx
from alpineroute.config import (
    CLIFF_DEG, GPX_DIR, HAZARD_CLIFF_M, HAZARD_RISE_M, SEGMENT_GAP_M, SEGMENT_MIN_M, SNOW_LIKELY_ABOVE_M,
    TRAIL_BUFFER_M,
)
from alpineroute.cost.steep import runs, slope_limits
from alpineroute.dem.edition import component, sample_line, version
from alpineroute.routing import check
from alpineroute.routing.gpx_graph import current_network
from alpineroute.routing.summary import STEP_M, TRAIL_SNAP_M, nearby_trails
from alpineroute.snow import observed, scenes

logger = logging.getLogger(__name__)

SNOW_RULE = "altitude_month_2026-12"     # change avec les seuils : un ancien itineraire garde le sien
LIBRARY_M = 30.0        # troncon "gpx" : la trace de la bibliotheque est au plus a ca
RING_M = (10, 20, 30, 40, HAZARD_CLIFF_M)
RING_EVERY = 2          # voisinage regarde un point sur deux, tous les 10 m


@dataclass
class Library:
    network: object         # graphe des memes traces : relu quand il change
    files: list
    lines: np.ndarray


_library_kept = None


def _library():
    global _library_kept
    net = current_network()
    if _library_kept is not None and _library_kept.network is net:
        return _library_kept
    entries, lines = [], []
    for e in load_index():
        for part in load_gpx(gpx_path(e["gpx_file"], GPX_DIR), e.get("origin") != "recorded") or []:
            entries.append(e)
            lines.append(shapely.linestrings(check.to_l93([(p[1], p[0]) for p in part])))
    _library_kept = Library(net, entries, np.array(lines, dtype=object))
    return _library_kept


def _nearest_trace(pts):
    """Entree de la bibliotheque suivie par chaque point, -1 si aucune."""
    lib = _library()
    out = np.full(len(pts), -1)
    if len(lib.lines):
        i, j = shapely.STRtree(lib.lines).query_nearest(shapely.points(pts), max_distance=LIBRARY_M, all_matches=False)
        out[i] = j
    return out, lib.files


def _trail_grades(pts, dist):
    """Cotation du sentier OSM le plus proche : 1 a 6, 0 sans cotation, -1 hors sentier. None si la couche manque."""
    trails = nearby_trails(pts)
    if trails is None:
        return None
    out = np.full(len(pts), -1)
    if len(trails):
        i, j = shapely.STRtree(trails.geometry.values).query_nearest(shapely.points(pts), max_distance=dist, all_matches=False)
        out[i] = trails["trail_class"].map(GRADE_OF).fillna(0).to_numpy(int)[j]
    return out


# T1 et T2 sont confondus dans la couche des sentiers
GRADE_OF = {"trail_t1t2": 2, "trail_t3": 3, "trail_t4": 4, "trail_t5": 5, "trail_t6": 6}


def origins_under(feature):
    """Origine de chaque point d'une ligne fournie : le sentier sous le pas qui y mene, sinon hors sentier.
    Sans couche de sentiers tout compte hors sentier."""
    xy = check.to_l93(feature["geometry"]["coordinates"])
    grades = _trail_grades((xy[:-1] + xy[1:]) / 2, TRAIL_SNAP_M)
    if grades is None:
        return ["offtrail"] * len(xy)
    out = ["offtrail" if g < 0 else f"osm_t{g}" if g else "osm" for g in grades]
    return out[:1] + out


def _kinds(origins, at, s, pts):
    """(nature, cotation) de chaque pas, d'apres l'origine du troncon."""
    o = np.array(origins, dtype=object)[np.clip(np.searchsorted(at, s), 1, len(origins) - 1)]
    kind = np.array(["trail" if v.startswith("osm") else v for v in o], dtype=object)
    grade = np.array([f"T{v[5:]}" if v.startswith("osm_t") else None for v in o], dtype=object)
    # sur la grille, la cotation du sentier suivi n'est pas dans l'origine
    bare = np.array([v == "osm" for v in o])
    near = _trail_grades(pts[bare], TRAIL_BUFFER_M["alpine"]) if bare.any() else None
    if near is not None:
        grade[bare] = [f"T{g}" if g > 0 else None for g in near]
    return kind, grade


def _around(pts):
    """(pied de falaise, bord d'un vide du relief) par point ; None sans relief."""
    some = pts[::RING_EVERY]
    a = np.arange(8) * np.pi / 4
    ring = np.array([(r * np.cos(t), r * np.sin(t)) for r in RING_M for t in a])
    near = sample_line((some[:, None] + np.vstack([[0, 0], ring])[None]).reshape(-1, 2), ("dem", "slope"))
    if near is None:
        return None
    z, slope = near["dem"].reshape(len(some), -1), near["slope"].reshape(len(some), -1)
    foot = ((np.nan_to_num(slope) > CLIFF_DEG) & (np.nan_to_num(z - z[:, :1], nan=-1) > HAZARD_RISE_M)).any(axis=1)
    edge = np.isnan(z).any(axis=1)
    back = np.minimum(np.arange(len(pts)) // RING_EVERY, len(some) - 1)
    return foot[back], edge[back]


def _close(flag, gap_m):
    """Bouche les trous plus courts que gap_m : une alerte ne clignote pas. Jamais l'inverse."""
    flag = flag.copy()
    for a, b in runs(~flag):
        if a > 0 and b < len(flag) and (b - a) * STEP_M < gap_m:
            flag[a:b] = True
    return flag


def _codes(values):
    """Valeurs quelconques -> entiers comparables."""
    seen = {}
    return np.array([seen.setdefault(v, len(seen)) for v in values])


def runs_of(code):
    """[(debut, fin exclue)] des suites de valeurs egales."""
    cuts = np.r_[0, np.flatnonzero(np.diff(code)) + 1, len(code)].tolist()
    return list(zip(cuts[:-1], cuts[1:]))


def _settle_short(code, min_m):
    """Un changement de quelques metres rejoint le troncon d'avant, ou celui d'apres au depart."""
    code = code.copy()
    for a, b in runs_of(code):
        if (b - a) * STEP_M < min_m and (a > 0 or b < len(code)):
            code[a:b] = code[a - 1] if a > 0 else code[b]
    return code


def snow_line(month, conditions="unknown"):
    """Altitude (m) ou la neige devient probable. Neves dits par le marcheur : la saison a un mois de retard ou
    d'avance, on prend le plus bas des trois seuils."""
    around = (month, (month - 2) % 12 + 1, month % 12 + 1) if conditions == "snowy" else (month,)
    return min(SNOW_LIKELY_ABOVE_M[m] for m in around)


def snow_likely(z, month, conditions="unknown", ice=None):
    """Neige probable par point, d'apres l'altitude, le mois et ce que dit le marcheur. Altitude inconnue : faux, et ca
    se dit ailleurs. Terrain dit sec : reste le glacier, ou les contours manquent."""
    likely = np.nan_to_num(z, nan=-1) >= snow_line(month, conditions)
    return likely & ice if conditions == "dry" and ice is not None else likely


SEEN = {scenes.UNKNOWN: "unknown", scenes.BARE: "bare", scenes.SNOW: "snow"}


def _snow_image(seen, step):
    """Bilan de l'image sur tout le trace."""
    m = {k: round(float((seen.state == k).sum()) * step) for k in SEEN} if seen else {}
    days = sorted({str(d) for d in seen.days if (seen.day == d.toordinal()).any()}) if seen else []
    return {"days": days, "snow_m": m.get(scenes.SNOW, 0), "bare_m": m.get(scenes.BARE, 0), "unknown_m": m.get(scenes.UNKNOWN, 0)}


def _osm_day(osm):
    return str(osm["date_osm"])[:10] if osm and osm.get("date_osm") else None


def _trace_info(entry, drawn):
    return {"file": entry["gpx_file"], "origin": "drawn" if drawn else "recorded", "added": entry.get("added")}


def describe(feature, profile, month, coarse_outside=False, provided=None, trip_day=None, conditions="unknown"):
    """Pose properties.segments. trip_day : jour de la sortie, la neige vue par satellite corrige la regle par mois. provided : {date} d'une ligne fournie, sinon la ligne vient du calcul."""
    props = feature["properties"]
    xy = check.to_l93(feature["geometry"]["coordinates"])
    s, _ = check._sampled(xy)
    # un pas de la ligne = un point au milieu
    s = (s[:-1] + s[1:]) / 2
    line = shapely.linestrings(xy)
    pts = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    n = len(s)
    step = line.length / n

    at = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    kind, grade = _kinds(props.get("origins") or origins_under(feature), at, s, pts)
    trace = np.full(n, -1)
    entries = []
    if provided is None:
        borrowed = np.isin(kind, ("gpx", "via_ferrata"))
        if borrowed.any():
            trace[borrowed], entries = _nearest_trace(pts[borrowed])
            for i in np.flatnonzero(trace >= 0):
                grade[i] = entries[trace[i]].get("grade")

    relief = sample_line(pts, ("dem", "slope"))
    nan = np.full(n, np.nan)
    z, slope = (nan, nan) if relief is None else (relief["dem"], relief["slope"])
    coarse = np.full(n, coarse_outside) if relief is None else relief["coarse"] | (np.isnan(z) & coarse_outside)
    given = np.array([np.nan if len(c) < 3 or c[2] is None else c[2] for c in feature["geometry"]["coordinates"]], float)
    if np.isfinite(given).sum() > 1:
        ok = np.isfinite(given)
        z = np.where(np.isfinite(z), z, np.interp(s, at[ok], given[ok]))
    void = np.isnan(slope) & ~coarse

    gdf = check._glaciers(xy)
    ice = None if gdf is None else shapely.contains_xy(shapely.union_all(gdf.geometry.values), pts[:, 0], pts[:, 1])
    ring = _around(pts)
    blind = coarse | void
    foot, edge = (np.zeros(n, bool), np.ones(n, bool)) if ring is None else ring
    if relief is None:
        edge = np.zeros(n, bool)        # tout est deja sur le relief de repli
    on_ice = np.ones(n, bool) if ice is None else ice
    hazard = _close(on_ice | foot | blind | edge, SEGMENT_GAP_M)
    snow = snow_likely(z, month, conditions, ice)
    image = None if trip_day is None else observed.along(pts, trip_day)
    if trip_day is not None:
        props["snow_image"] = _snow_image(image, step)
    # 0 rien, 1 probable, 2 vue : un troncon vu et un troncon suppose restent distincts. Un sol nu sur l'image
    # n'efface rien, il se dit a part
    snow = _close(snow, SEGMENT_GAP_M).astype(int)
    if image:
        snow[_close(image.state == scenes.SNOW, SEGMENT_GAP_M)] = 2
    ground = np.where(void, "none", np.where(coarse, "copernicus_30m", "lidar_1m"))

    code = _codes(zip(kind, grade, trace, on_ice))
    main = _settle_short(code, SEGMENT_MIN_M)
    side = _settle_short(_codes(zip(main, hazard, snow, ground)), SEGMENT_MIN_M)
    parts = []
    for a, b in runs_of(side):
        # terrain majoritaire du troncon ; une alerte, elle, vaut des qu'elle existe
        label = np.bincount(main[a:b]).argmax(), hazard[a:b].any(), snow[a:b].max(), ground[(a + b) // 2]
        if parts and parts[-1][2] == label:
            parts[-1] = (parts[-1][0], b, label)
        else:
            parts.append((a, b, label))
    limit = None if profile is None else slope_limits(profile)[0]
    drawn = props.get("drawn_spans") or []
    osm = component("osm")
    out = []
    for a, b, (what, unsure, snowy, below) in parts:
        here = slice(a, b)
        mid = int(np.flatnonzero(code == what)[0])      # n'importe quel point de cette nature
        k, m = kind[mid], (a + b) / 2 * step / 1000
        seen = slope[here][np.isfinite(slope[here]) & ~coarse[here]]
        seg = {
            "from_km": round(a * step / 1000, 3), "to_km": round(b * step / 1000, 3), "length_m": round((b - a) * step),
            "kind": k,
            "source": "provided" if provided is not None else
                      "library" if trace[mid] >= 0 else {"trail": "osm", "via_ferrata": "osm", "offtrail": "computed"}.get(k, "library"),
            "grade": grade[mid],
            "max_slope_deg": round(float(seen.max())) if len(seen) else None,
            "beyond_profile_m": None if limit is None or not len(seen) or k in ("trail", "via_ferrata") else round(float((seen > limit).sum()) * step),
            "glacier": None if ice is None else bool(ice[mid]),
            "relief": str(below),
            "relief_edge": bool(edge[here].any()),
            "objective_hazards": "not_assessed" if unsure else "none_reported",
            "snow_likely": bool(snowy),
        }
        if image:
            # neige des qu'un point en montre, sans neige seulement si l'image voit presque tout
            at_points = image.state[here]
            what_seen = scenes.SNOW if snowy == 2 else scenes.BARE if (at_points == scenes.BARE).mean() > 0.8 else scenes.UNKNOWN
            seg["snow_seen"] = SEEN[what_seen]
            if what_seen != scenes.UNKNOWN:
                seg["snow_day"] = date.fromordinal(int(image.day[here][at_points == what_seen].min())).isoformat()
        if seg["glacier"]:
            seg["glacier_years"] = check._contour_years(shapely.get_coordinates(substring(line, a * step, b * step)), gdf)
        if provided is not None:
            seg["observed"] = provided.get("date")
        elif trace[mid] >= 0:
            seg["trace"] = _trace_info(entries[trace[mid]], any(x <= m <= y for x, y in drawn) or entries[trace[mid]].get("origin") == "drawn")
            seg["observed"] = None      # nos traces n'ont pas d'horodatage
        elif seg["source"] == "osm":
            seg["observed"] = _osm_day(osm)
        out.append(seg)
    props["segments"] = out
    return out


PROFILE_KEYS = ("activity", "max_grade", "glacier", "climbing", "max_slope_deg", "max_step_m", "stay_on_trails",
                "avoid_glacier", "pace")


def validity(ctx):
    """Sur quoi repose la reponse : profil, mois, versions et dates des donnees."""
    mnt, osm, ice = component("mnt"), component("osm"), component("glaciers")
    profile = ctx.profile
    return {
        "profile": None if profile is None else {k: getattr(profile, k) for k in PROFILE_KEYS},
        "month": ctx.req.month,
        "date": str(ctx.req.date) if ctx.req.date else None,
        "conditions": ctx.req.conditions,
        "snow_rule": SNOW_RULE,
        "edition": version(),
        "relief": mnt and {"source": mnt.get("source"), "resolution_m": mnt.get("resolution_m"),
                           "dates": [str(d)[:10] for d in mnt.get("date_edition") or []], "fallback": mnt.get("coarse_source")},
        "osm_date": _osm_day(osm),
        "glaciers": ice and [{"source": k, "dates": [str(d)[:10] for d in v["date_min_mediane_max"][::2]]}
                             for k, v in (ice.get("sources") or {}).items() if isinstance(v, dict) and v.get("date_min_mediane_max")],
        "elevation_source": "edition" if mnt else "ign",
    }
