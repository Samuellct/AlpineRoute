# fichier GPX d'un itineraire : un trkseg par troncon, motifs, avertissements, dates des donnees et credits
# GPX 1.1 n'a ni nom ni type sur un trkseg : ils vont dans ses extensions, et la liste est redite dans la description

import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import gpxpy.gpx
import numpy as np

from alpineroute.alpine.index import load_index
from alpineroute.routing.check import to_l93
from alpineroute.stages.context import PROFILE_REASON_TEXT, _fr

NS = "urn:alpineroute:gpx:1"
ODBL = "https://opendatacommons.org/licenses/odbl/1-0/"
DATA_CREDIT = "Données : contributeurs d'OpenStreetMap (ODbL), IGN, ESA WorldCover, Copernicus GLO-30, RGI 7.0."
SNOW_CREDIT = "Neige : données Copernicus Sentinel modifiées."
# la phrase validee avec le niveau, la meme que consent.text a l'ecran
LIMITS_TEXT = ("Dangers non évalués. Izardo propose un itinéraire sans voir l'état du terrain. Regarde-le bien avant de partir, "
               "et fais demi-tour si tu as un doute.")
SUMMER_TEXT = "Cotations et durée d'été. Risque d'avalanche non évalué."
STALE_TEXT = "Réglages modifiés depuis ce calcul."
# ils parlent d'un autre trace que celui du fichier
OTHER_ROUTE = ("out_of_profile_alternative", "no_route_in_profile")

_KIND_TEXT = {"trail": "Sentier", "gpx": "Trace GPX", "via_ferrata": "Via ferrata", "offtrail": "Hors sentier"}
_SOURCE_TEXT = {"osm": "OSM", "library": "bibliothèque", "computed": "calculé", "provided": "tracé fourni"}
_ACTIVITY_TEXT = {"hiking": "randonnée", "alpinism": "alpinisme"}


def _km(v):
    return f"{v:.2f}".replace(".", ",")


def segment_name(seg):
    """« Sentier T3 (OSM), glacier, neige probable »"""
    grade = seg.get("grade")
    text = _KIND_TEXT.get(seg["kind"], "Tronçon") + (f" {grade}" if grade else "")
    text += f" ({_SOURCE_TEXT.get(seg['source'], seg['source'])})"
    if not grade and seg["kind"] != "offtrail":
        text += ", cotation inconnue"
    if seg.get("glacier"):
        text += ", glacier"
    if seg.get("relief") != "lidar_1m":
        text += ", pente non vérifiée"
    if seg.get("snow_likely"):
        text += ", neige vue par satellite" if seg.get("snow_seen") == "snow" else ", neige probable"
    return text


def _cut(coords, segs):
    """Ligne coupee aux bornes des troncons ; le point de coupe est repris des deux cotes. -> [(troncon, points)]"""
    if not segs:
        return [(None, coords)]
    xy = to_l93(coords)
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    # les bornes sont arrondies au metre, la derniere tombe sur l'arrivee
    ends = [min(1000 * s["to_km"], at[-1]) for s in segs[:-1]] + [at[-1]]

    def point(d):
        i = min(max(int(np.searchsorted(at, d)), 1), len(at) - 1)
        a, b, step = coords[i - 1], coords[i], at[i] - at[i - 1]
        t = (d - at[i - 1]) / step if step else 0
        z = [p[2] if len(p) > 2 else None for p in (a, b)]
        return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), None if None in z else z[0] + t * (z[1] - z[0])]
    out, start, first = [], 0.0, coords[0]
    for seg, end in zip(segs, ends):
        last = coords[-1] if end == at[-1] else point(end)
        inside = [c for c, d in zip(coords, at) if start + 0.01 < d < end - 0.01]
        out.append((seg, [first, *inside, last]))
        start, first = end, last
    return out


def _extension(seg):
    out = []
    for tag, value in (("name", segment_name(seg)), ("type", seg["kind"]), ("source", seg["source"]), ("grade", seg.get("grade")),
                       ("hazards", "not_assessed"), ("snow", None if not seg.get("snow_likely") else "seen" if seg.get("snow_seen") == "snow" else "likely")):
        if value is not None:
            e = ET.Element(f"{{{NS}}}{tag}")
            e.text = value
            out.append(e)
    return out


def _settings_text(p):
    found = []
    if p.get("max_slope_deg"):
        found.append(f"pente de {p['max_slope_deg']}° au plus hors sentier")
    if p.get("max_step_m") is not None and (p["climbing"] or p["activity"] == "alpinism"):
        found.append(f"ressauts de {p['max_step_m']} m au plus" if p["max_step_m"] else "aucun ressaut")
    if p.get("stay_on_trails"):
        found.append("sentiers préférés")
    # ecrit des que le glacier est accepte : c'est ce reglage qui pese le plus
    if p["glacier"]:
        found.append("glacier évité si possible" if p.get("avoid_glacier", True) else "glacier non évité")
    if p.get("pace", 1) != 1:
        found.append(f"allure x {p['pace']:g}".replace(".", ","))
    return "".join(", " + x for x in found)


_CONDITIONS_TEXT = {"dry": "sec", "snowy": "névés"}


def _when_text(v):
    day = v.get("date")
    when = f"Sortie le {day[8:]}/{day[5:7]}/{day[:4]}" if day else f"Mois : {v['month']}"
    return f"{when}, terrain : {_CONDITIONS_TEXT.get(v.get('conditions'), 'non précisé')}."


def _profile_line(v):
    p = v.get("profile")
    if not p:
        return None
    return (f"Profil : {_ACTIVITY_TEXT[p['activity']]}, T{p['max_grade']} au plus, {'avec' if p['glacier'] else 'sans'} glacier, "
            f"{'avec' if p['climbing'] else 'sans'} escalade{_settings_text(p)}. {_when_text(v)}")


def _data_line(v):
    found = []
    if v.get("relief") and v["relief"].get("dates"):
        found.append(f"relief {v['relief']['dates'][0]} à {v['relief']['dates'][-1]}")
    if v.get("osm_date"):
        found.append(f"sentiers {v['osm_date']}")
    days = [d for g in v.get("glaciers") or [] for d in g["dates"]]
    if days:
        found.append(f"glaciers {min(days)[:4]} à {max(days)[:4]}")
    return "Dates des données : " + ", ".join(found) + "." if found else None


def _snow_lines(props):
    if not any(s.get("snow_likely") for s in props.get("segments") or []):
        return []
    url = props.get("avalanche_bulletin")
    return [SUMMER_TEXT, f"Bulletin d'avalanche : {url}"] if url else [SUMMER_TEXT]


def _trace_credits(files):
    """Auteur et licence des traces de la bibliotheque suivies."""
    known = {e["gpx_file"]: e for e in load_index()} if files else {}
    return [f"Trace {f} : {known[f].get('author') or 'auteur inconnu'}, {known[f].get('license') or 'licence inconnue'}."
            for f in files if f in known]


def to_gpx(feature, name, warnings=(), stale=False):
    """feature : itineraire de l'API. warnings : ceux du calcul entier, ceux du trace y sont ajoutes."""
    props = feature["properties"]
    reasons = [PROFILE_REASON_TEXT.get(v["reason"], v["reason"]) for v in props.get("out_of_profile") or []]
    title = f"HORS PROFIL - {name}" if reasons else name
    v = props.get("validity") or {}
    dur = props.get("duration")
    facts = f"{_fr(props['distance_km'])} km, D+ {props['dplus_m']} m, D- {props['dminus_m']} m"
    if dur:
        facts += f", {_fr(dur['p25_h'])} à {_fr(dur['p75_h'])} h"
    notes = [w["message"] for w in [*warnings, *(props.get("warnings") or [])] if w["code"] not in OTHER_ROUTE]
    parts = _cut(feature["geometry"]["coordinates"], props.get("segments") or [])
    lines = [LIMITS_TEXT, f"HORS PROFIL : {', '.join(reasons)}." if reasons else None, STALE_TEXT if stale else None, facts + ".",
             _profile_line(v), *dict.fromkeys(notes), *_snow_lines(props),
             *(f"km {_km(s['from_km'])} à {_km(s['to_km'])} : {segment_name(s)}" for s, _ in parts if s),
             _data_line(v), DATA_CREDIT, SNOW_CREDIT if (props.get("snow_image") or {}).get("days") else None, *_trace_credits(props.get("gpx_sources") or [])]
    text = "\n".join(x for x in lines if x)

    gpx = gpxpy.gpx.GPX()
    gpx.nsmap["alpineroute"] = NS
    gpx.creator = "Izardo"
    gpx.name, gpx.description, gpx.time = title, text, datetime.now(timezone.utc)
    gpx.copyright_author, gpx.copyright_license = DATA_CREDIT, ODBL
    track = gpxpy.gpx.GPXTrack(name=title, description=text)
    track.type = (dur or {}).get("activity")
    gpx.tracks.append(track)
    for seg, points in parts:
        s = gpxpy.gpx.GPXTrackSegment([gpxpy.gpx.GPXTrackPoint(latitude=round(p[1], 6), longitude=round(p[0], 6),
                                                              elevation=p[2] if len(p) > 2 and p[2] is not None else None)
                                       for p in points])
        if seg:
            s.extensions = _extension(seg)
        track.segments.append(s)
    return gpx.to_xml(version="1.1")
