# trajets temoins : pas de trace humaine, une regle ecrite d'avance pour chacun (refset/witnesses.json)
# chaque trajet est calcule sans puis avec la bibliotheque GPX. regles :
#   status         "ok" ou "out_of_profile" (refus attendu)
#   reason         motif attendu du refus
#   max_slowdown   duree avec la bibliotheque / duree sans, au plus
#   not_first      trace qui ne doit pas etre en premier choix
#   usual          chemins pris en vrai : l'itineraire doit ressembler a l'un d'eux (hint : avis indicatif)
# et pour tous : ni glacier, ni cotation, ni via ferrata, ni pente hors profil en premier choix, pas de saut
# en ligne droite hors sentier, glacier annonce = mesure, altitude partout

import json
import os

import numpy as np

from bench import geo, metrics

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refset", "witnesses.json")
PROFILES = {"T2": dict(max_grade=2, glacier=False, climbing=False), "T4": dict(max_grade=4, glacier=False, climbing=False),
            "alpinisme": dict(max_grade=6, glacier=True, climbing=False, activity="alpinism"),
            **{f"alpinisme T{g}": dict(max_grade=g, glacier=True, climbing=False, activity="alpinism") for g in (2, 3)}}


def load():
    with open(PATH, encoding="utf-8") as f:
        d = json.load(f)
    return d["usual"] + [{**w, "start_lonlat": d["points"][w["from"]], "end_lonlat": d["points"][w["to"]]} for w in d["witnesses"]]


def hard_trail_m(feature, prof):
    """Metres sur un sentier OSM plus difficile que le profil, quelle que soit l'etiquette. T1 et T2 sont confondus dans la couche."""
    from alpineroute.routing import check
    return 1000 * check.hard_trail_km(feature, max(prof["max_grade"], 2))


def _off_trail_faults(xy, origins, prof):
    """Metres hors sentier trop raides pour le profil, au-dela de ce que le banc tolere, et plus long saut."""
    from alpineroute.dem.edition import sample_line
    slope, run = metrics.profile_slope(prof)
    d, s = geo.sampled(xy, 5.0)
    ground = sample_line(d)
    steep = np.zeros(len(d), bool) if ground is None else np.nan_to_num(ground["slope"]) > slope
    longest = max(metrics.runs_over(steep & metrics.off_trail(xy, origins, prof)(d, s), s) or [0.0])
    step = np.r_[0, np.hypot(*np.diff(xy, axis=0).T)]
    jump = float(step[np.array(origins) == "offtrail"].max(initial=0.0))
    return dict(pente=round(longest) if longest > run else 0, saut=round(jump) if jump > metrics.THRESH["max_gap_m"] else 0)


def _measure(w, ice_area):
    """Un calcul. -> {status, hours, sources, out} ; out : metres hors profil en premier choix"""
    from alpineroute.api.models import HikerProfile, RouteRequest
    from alpineroute.pipeline import run_pipeline
    from alpineroute.routing import check
    prof = PROFILES[w["profile"]]
    (slon, slat), (elon, elat) = w["start_lonlat"], w["end_lonlat"]
    res = run_pipeline(RouteRequest(start_lat=slat, start_lon=slon, end_lat=elat, end_lon=elon, save=False,
                                    profile=HikerProfile(**prof)), keep_origins=True)
    f = res.get("route") or res["routes"][0]
    p = f["properties"]
    c = np.array([q[:2] for q in f["geometry"]["coordinates"]], float)
    xy = geo.to93(c[:, 0], c[:, 1])
    area = ice_area(xy)
    total = geo.length(xy)
    ice = check._inside_m(xy, area)
    out = {}
    if res.get("route") is not None:
        out = {**metrics.beyond_m(xy, p["origins"], prof), **_off_trail_faults(xy, p["origins"], prof)}
        if (hard := hard_trail_m(f, prof)) >= metrics.HARD_TRAIL_M:
            out["cotation_osm"] = round(hard)
        if not prof["glacier"]:
            clear = check.around([(slat, slon), (elat, elon)])
            out["glacier"] = round(check._inside_m(xy, area.difference(clear)))
            if out["glacier"] <= metrics.GLACIER_TOUCH_M:
                out["glacier"] = 0
    told = p.get("glacier_pct")
    near = [metrics.similarity(xy, geo.to93(*np.array(u, float).T)) for u in w.get("usual") or []]
    alike = max((min(s["precision_60m"], s["recall_60m"]) for s in near), default=None)
    return dict(alike=alike, status=res["status"], reasons=[v["reason"] for v in p.get("out_of_profile") or []],
                flat_points=sum(len(q) < 3 or q[2] is None for q in f["geometry"]["coordinates"]), strategy=res.get("strategy"), km=round(total / 1000, 2),
                hours=(p.get("duration") or {}).get("moving_h"), sources=p.get("gpx_sources") or [],
                glacier_pct=told, glacier_measured_pct=round(100 * ice / total, 1), out={k: v for k, v in out.items() if v})


def verdict(w, without, with_lib):
    """-> (ok, attendu, obtenu, pourquoi)"""
    want, why = [], []
    if "usual" in w:
        want.append("un des chemins habituels")
        if with_lib["alike"] < metrics.THRESH["pass_min"]:
            why.append(f"{100 * with_lib['alike']:.0f} % en commun avec le plus proche")
    if "status" in w:
        want.append({"ok": "dans le profil", "out_of_profile": "refus"}[w["status"]] + (f", motif {w['reason']}" if "reason" in w else ""))
        for name, r in (("sans", without), ("avec", with_lib)):
            if r["status"] != w["status"]:
                why.append(f"{name} bibliotheque : {r['status']}")
    for name, r in (("sans", without), ("avec", with_lib)):
        if r["out"]:
            why.append(f"{name} bibliotheque, hors profil en premier choix : {r['out']}")
        if "reason" in w and w["reason"] not in r["reasons"]:
            why.append(f"{name} bibliotheque, motifs : {', '.join(r['reasons']) or 'aucun'}")
        if r["flat_points"]:
            why.append(f"{name} bibliotheque, {r['flat_points']} points sans altitude")
        if r["glacier_pct"] is None or abs(r["glacier_pct"] - r["glacier_measured_pct"]) > metrics.THRESH["glacier_tol_pct"]:
            why.append(f"{name} bibliotheque, glacier annonce {r['glacier_pct']} %, mesure {r['glacier_measured_pct']} %")
    if "max_slowdown" in w:
        want.append(f"au plus {w['max_slowdown']} fois la duree sans bibliotheque")
        if with_lib["hours"] > w["max_slowdown"] * without["hours"]:
            why.append(f"{with_lib['hours'] / without['hours']:.2f} fois plus long avec la bibliotheque")
    if "not_first" in w:
        want.append(f"{w['not_first']} jamais en premier choix")
        if with_lib["status"] == "ok" and any(w["not_first"] in s for s in with_lib["sources"]):
            why.append(f"{w['not_first']} en premier choix")
    got = f"{without['hours']} h sans, {with_lib['hours']} h avec" + ("" if without["status"] == "ok" else ", refus")
    return not why, ", ".join(want), got, " ; ".join(why)


def run(w, set_library):
    """Ligne du tableau des temoins. set_library(exclues) choisit les traces chargees."""
    from alpineroute.routing.check import glacier_area
    row = dict(id=w["id"], profile=w["profile"], ok=False, want="", got="erreur")
    if w.get("expected_failure"):
        row["expected"] = w["expected_failure"]
    elif w.get("hint"):
        row["hint"] = True
    try:
        set_library(None)
        without = _measure(w, glacier_area)
        set_library(())
        with_lib = _measure(w, glacier_area)
    except Exception as e:
        return {**row, "why": f"{type(e).__name__}: {e}"[:200]}
    ok, want, got, why = verdict(w, without, with_lib)
    return {**row, "ok": ok, "want": want, "got": got, "why": why, "without": without, "with": with_lib}
