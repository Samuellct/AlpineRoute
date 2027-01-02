# alimente le jeu de reference : traces hors depot + lignes du manifeste refset/couples.json
#   python -m bench.refset_tools c2c [--per-class 12]   # itineraires de topo camptocamp, CC BY-SA seulement
#   python -m bench.refset_tools coros                  # FIT de l'auteur -> GPX, calibration seulement
#   python -m bench.refset_tools control [--fetch]      # jeu de controle -> refset/control.json
# le manifeste ne garde que depart / arrivee / licence des topos ; les geometries restent dans REFSET_DIR,
# et tout ce qui situe ou date une trace non publiable dans couples_tiers.json du meme dossier

import argparse
import datetime as dt
import glob
import json
import math
import os
import re
import time
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from bench import geo

HERE = os.path.dirname(os.path.abspath(__file__))
COUPLES = os.path.join(HERE, "refset", "couples.json")
COROS_DIR = os.environ.get("ALPINEROUTE_COROS_DIR",
                           os.path.expanduser("~/Documents/AlpineRoute-hors-depot/traces_coros"))
C2C_API = "https://api.camptocamp.org"
# memes zones que le banc d'audit (WGS84)
ZONES = {"chamonix": (6.78, 45.85, 6.97, 46.00), "contamines": (6.68, 45.73, 6.87, 45.88)}
C2C_ACTS = {"hiking": "rando", "mountain_climbing": "alpinisme", "snow_ice_mixed": "alpinisme"}
MIN_STRAIGHT_M = 800.0
LEG_MAX_M = 12000.0
LEG_TARGET_M = 8000.0
CORE_DETOUR = 2.2
CONTROL = os.path.join(HERE, "refset", "control.json")
CONTROL_DIR = "c2c-controle"
SAME_ROUTE = 0.85           # part d'une trace deja connue, a 60 m pres : doublon


def _merc(lon, lat):
    return lon * 20037508.34 / 180, math.log(math.tan((90 + lat) * math.pi / 360)) / (math.pi / 180) * 20037508.34 / 180


def _unmerc(x, y):
    return x * 180 / 20037508.34, math.degrees(2 * math.atan(math.exp(y / 20037508.34 * math.pi)) - math.pi / 2)


def _load():
    with open(COUPLES, encoding="utf-8") as f:
        return json.load(f)


def _save(couples):
    with open(COUPLES, "w", encoding="utf-8", newline="\n") as f:
        json.dump(couples, f, ensure_ascii=False, indent=1)


def _next_id(couples):
    return max(int(c["id"].split("-")[1]) for c in geo.load_couples() + couples) + 1


def _moving_s(xy, t, vmin=0.15):
    ok = np.isfinite(t)
    if ok.sum() < 3:
        return None
    dd = np.hypot(*np.diff(xy, axis=0).T)
    dts = np.diff(t)
    good = dts > 0
    mv = good & (dd / np.where(good, dts, 1) >= vmin)
    return int(dts[mv].sum())


def _couple(cid, lonlat, i0, i1, t=None, **kw):
    """ligne du manifeste pour la portion [i0, i1] d'une trace (lon, lat)"""
    xy = geo.to93(lonlat[i0:i1 + 1, 0], lonlat[i0:i1 + 1, 1])
    straight = float(np.hypot(*(xy[-1] - xy[0])))
    ln = geo.length(xy)
    c = dict(id=f"REF-{cid:03d}", **kw)
    c.update(start_lonlat=[round(float(lonlat[i0, 0]), 5), round(float(lonlat[i0, 1]), 5)],
             end_lonlat=[round(float(lonlat[i1, 0]), 5), round(float(lonlat[i1, 1]), 5)],
             straight_m=round(straight), ref_len_m=round(ln), detour_ratio=round(ln / max(straight, 1), 2))
    c["coeur"] = c["detour_ratio"] <= CORE_DETOUR
    mv = _moving_s(xy, t[i0:i1 + 1]) if t is not None else None
    c["timed"] = mv is not None
    c["moving_s"] = mv
    c["point_range"] = [int(i0), int(i1)]
    return c


def legs(lonlat):
    """decoupe deterministe d'une trace en couples (i0, i1, type) :
    boucle ou aller-retour -> aller jusqu'au point le plus eloigne ; plus de 12 km -> troncons de ~8 km"""
    xy = geo.to93(lonlat[:, 0], lonlat[:, 1])
    d = geo.cum(xy)
    if len(xy) < 3 or d[-1] < MIN_STRAIGHT_M:
        return []
    end = len(xy) - 1
    kind = "trace_complete"
    if np.hypot(*(xy[-1] - xy[0])) < max(MIN_STRAIGHT_M, 0.35 * d[-1]):
        end = int(np.argmax(np.hypot(*(xy - xy[0]).T)))
        kind = "aller_de_boucle"
    if d[end] <= LEG_MAX_M:
        cuts = [(0, end)]
    else:
        n = math.ceil(d[end] / LEG_TARGET_M)
        idx = [0] + [int(np.searchsorted(d, d[end] * k / n)) for k in range(1, n)] + [end]
        cuts = list(zip(idx[:-1], idx[1:]))
        kind = "troncon"
    out = []
    for i0, i1 in cuts:
        if np.hypot(*(xy[i1] - xy[i0])) >= MIN_STRAIGHT_M:
            out.append((i0, i1, kind))
    return out


# ---- camptocamp : itineraires de topo ----

def _c2c_get(path, params=None):
    import httpx
    r = httpx.get(f"{C2C_API}/{path}", params=params, headers={"User-Agent": "python-httpx"}, timeout=60)
    r.raise_for_status()
    return r.json()


def _c2c_lines(geom_detail):
    g = json.loads(geom_detail)
    lines = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
    pts = [_unmerc(p[0], p[1]) for line in lines for p in line]
    return np.array(pts, float)


def _in_france(lon, lat):
    """une dalle Lidar HD sous le point = France (le banc n'a ni MNT 1 m ni valhalla ailleurs)"""
    from alpineroute.dem.download import discover_tiles
    x, y = geo.to93(lon, lat)[0]
    return bool(discover_tiles({"xmin": x - 5, "ymin": y - 5, "xmax": x + 5, "ymax": y + 5}))


def _c2c_list(act, west, south, east, north):
    """Ids des topos avec trace dans l'emprise WGS84."""
    x0, y0 = _merc(west, south)
    x1, y1 = _merc(east, north)
    out, off = [], 0
    while True:
        docs = _c2c_get("routes", {"bbox": f"{x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}", "act": act,
                                   "limit": 100, "offset": off, "pl": "fr"}).get("documents", [])
        out += [o["document_id"] for o in docs if o["geometry"].get("has_geom_detail")]
        time.sleep(1.5)
        if len(docs) < 100:
            return out
        off += 100


def cmd_c2c(per_class, refset_dir):
    couples = _load()
    known = {c.get("url") for c in couples}
    out_dir = os.path.join(refset_dir, "c2c-route")
    os.makedirs(out_dir, exist_ok=True)
    cands = []
    for zone, (w, s, e, n) in ZONES.items():
        for act in C2C_ACTS:
            cands += [(zone, act, did) for did in _c2c_list(act, w, s, e, n)]
    # ordre stable : par id, une seule fois chaque itineraire
    seen, ordered = set(), []
    for zone, act, did in sorted(cands, key=lambda c: c[2]):
        if did not in seen:
            seen.add(did)
            ordered.append((zone, act, did))
    print(f"{len(ordered)} itineraires avec geometrie")

    quota = {(z, cl): per_class // len(ZONES) for z in ZONES for cl in set(C2C_ACTS.values())}
    nid = _next_id(couples)
    added = 0
    for zone, act, did in ordered:
        cl = C2C_ACTS[act]
        url = f"https://www.camptocamp.org/routes/{did}"
        if quota[(zone, cl)] <= 0 or url in known:
            continue
        time.sleep(3)  # courtoisie
        j = _c2c_get(f"routes/{did}")
        lic = (j.get("license") or {}).get("id") or j.get("license") or ""
        if not str(lic).startswith("CC-BY-SA"):
            continue
        acts = j.get("activities") or []
        if any(a not in C2C_ACTS for a in acts):
            continue  # pas de ski / escalade pure : ete a pied seulement
        lonlat = _c2c_lines(j["geometry"]["geom_detail"])
        if len(lonlat) < 2:
            continue
        xy = geo.to93(lonlat[:, 0], lonlat[:, 1])
        ln = geo.length(xy)
        if not (MIN_STRAIGHT_M <= np.hypot(*(xy[-1] - xy[0])) and ln <= 22000):
            continue
        if not (_in_france(*lonlat[0]) and _in_france(*lonlat[-1])):
            print("hors France, ignore:", did)
            continue
        with open(os.path.join(out_dir, f"{did}.json"), "w", encoding="utf-8") as f:
            json.dump(j, f, ensure_ascii=False)
        title = (j.get("locales") or [{}])[0].get("title") or ""
        c = _couple(nid, lonlat, 0, len(lonlat) - 1, zone=zone, classe=cl, pair_type="itineraire_topo",
                    source="camptocamp-topo", licence=str(lic), publiable=True, url=url, date=None,
                    source_file=f"c2c-route/{did}")
        couples.append(c)
        known.add(url)
        nid += 1
        added += 1
        quota[(zone, cl)] -= 1
        print(c["id"], zone, cl, did, title[:40], c["ref_len_m"], "m")
    _save(couples)
    print(f"{added} couples camptocamp ajoutes, {len(couples)} au total")


# ---- jeu de controle : jamais utilise pour regler, calcule une seule fois par version ----

def fetch_control(refset_dir):
    """Telecharge les topos de l'edition qui ne sont pas deja la."""
    from alpineroute.dem.edition import component
    b = component("mnt")["bbox_l93"]
    b = b if isinstance(b, dict) else dict(zip(("xmin", "ymin", "xmax", "ymax"), b))
    (w, s), (e, n) = geo.to84(np.array([[b["xmin"], b["ymin"]], [b["xmax"], b["ymax"]]], float))
    out_dir = os.path.join(refset_dir, CONTROL_DIR)
    os.makedirs(out_dir, exist_ok=True)
    known = {c["url"].rsplit("/", 1)[-1] for c in _load() if c.get("url")}
    ids = sorted({i for act in C2C_ACTS for i in _c2c_list(act, w, s, e, n)})
    todo = [i for i in ids if str(i) not in known and not os.path.exists(os.path.join(out_dir, f"{i}.json"))]
    print(f"{len(ids)} topos avec trace, {len(todo)} a telecharger", flush=True)
    for did in todo:
        time.sleep(3)  # courtoisie
        j = _c2c_get(f"routes/{did}")
        with open(os.path.join(out_dir, f"{did}.json"), "w", encoding="utf-8") as f:
            json.dump(j, f, ensure_ascii=False)


def _covered(a, trees):
    """a est-elle deja presque entierement dans une autre trace ? Un morceau de trace connue compte aussi."""
    return any(float((t.query(a)[0] <= 60).mean()) > SAME_ROUTE for t in trees)


def _control_profile(doc, classe):
    """Profil juge : la cotation de randonnee du topo, sinon celui de la classe."""
    grade = re.match(r"T([1-6])", doc.get("hiking_rating") or "")
    if classe == "rando" and grade:
        return dict(max_grade=int(grade[1]), glacier=False, climbing=False)
    return None


def _pieces(xy, i0, i1):
    """Morceaux de 4, 3 puis 2 km sans chevauchement, pour garder ce qu'une longue trace a d'exploitable."""
    d = geo.cum(xy)
    for size in (4000.0, 3000.0, 2000.0):
        at = d[i0]
        while at + size <= d[i1] + 1:
            a, b = int(np.searchsorted(d, at)), min(int(np.searchsorted(d, at + size)), i1)
            yield a, b
            at += 500


def select_control(docs, taken, has_relief, off_share):
    """Couples de controle, sans jamais regarder un itineraire de l'app.
    docs : [(id, topo)] ; taken : traces L93 deja au banc ; -> (couples, motifs d'ecart comptes)"""
    from bench.criteria import stratum
    from bench.human import COARSE_SHARE, coarse_share
    kept, why = [], Counter()
    seen = [cKDTree(geo.densify(t, 20.0)) for t in taken]

    def reject(xy, line):
        straight = float(np.hypot(*(xy[-1] - xy[0])))
        if straight < MIN_STRAIGHT_M:
            return "trop court"
        if geo.length(xy) > CORE_DETOUR * straight:
            return "detour"
        if coarse_share(xy) > COARSE_SHARE:
            return "trace dessinee"
        if not has_relief(line):
            return "hors du relief a 1 m"
        return "doublon" if _covered(line, seen) else None

    for did, doc in docs:
        acts = set(doc.get("activities") or [])
        lic = (doc.get("license") or {}).get("id") or ""
        if not lic.startswith("CC-BY-SA") or not acts & set(C2C_ACTS):
            why["licence ou activite"] += 1
            continue
        lonlat = _c2c_lines(doc["geometry"]["geom_detail"])
        if len(lonlat) < 3:
            why["trace dessinee"] += 1
            continue
        classe = "alpinisme" if any(C2C_ACTS.get(a) == "alpinisme" for a in acts) else "rando"
        whole = geo.to93(*lonlat.T)
        used = []

        def keep(i0, i1, kind):
            xy = whole[i0:i1 + 1]
            if len(xy) < 5 or any(i0 < y and i1 > x for x, y in used):
                return "trop court"
            line = geo.densify(xy, 20.0)
            bad = reject(xy, line)
            if bad is None:
                off = off_share(line)
                c = _couple(0, lonlat, i0, i1, classe=classe, pair_type=kind, source="camptocamp-topo", licence=lic,
                            publiable=True, url=f"https://www.camptocamp.org/routes/{did}", source_file=f"{CONTROL_DIR}/{did}")
                c.update(id=f"CTL-{len(kept) + 1:03d}", terrain=stratum(off), hors_sentier=round(off, 3),
                         profil=_control_profile(doc, classe))
                for k in ("coeur", "timed", "moving_s"):
                    c.pop(k)
                kept.append(c)
                seen.append(cKDTree(line))
                used.append((i0, i1))
            return bad

        cuts = legs(lonlat)
        bad = [keep(*cut) for cut in cuts]
        for a, b in _pieces(whole, 0, len(whole) - 1):
            keep(a, b, "morceau")
        if not used:
            why[next((x for x in bad if x), "trop court")] += 1
    return kept, why


def cmd_control(refset_dir):
    from alpineroute.dem.edition import sample_line, signature
    from bench.human import off_trail_share
    docs = []
    for f in sorted(glob.glob(os.path.join(refset_dir, CONTROL_DIR, "*.json")), key=lambda f: int(os.path.basename(f)[:-5])):
        with open(f, encoding="utf-8") as fh:
            docs.append((os.path.basename(f)[:-5], json.load(fh)))

    def has_relief(line):
        z = sample_line(line)
        return z is not None and bool((np.isfinite(z["dem"]) & ~z["coarse"]).mean() > 0.99)
    taken = [geo.reference_xy(c) for c in geo.load_couples()]
    kept, why = select_control(docs, taken, has_relief, off_trail_share)
    with open(CONTROL, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(meta=dict(date=dt.date.today().isoformat(), edition=signature(), topos=len(docs),
                                 ecartes=dict(why.most_common())), couples=kept), f, ensure_ascii=False, indent=1)
    print(len(docs), "topos,", len(kept), "couples", dict(Counter(c["terrain"] for c in kept)))
    print("traces distinctes", {t: len({c["url"] for c in kept if c["terrain"] == t}) for t in {c["terrain"] for c in kept}})
    print("par classe et profil", Counter((c["classe"], (c["profil"] or {}).get("max_grade")) for c in kept))
    print("ecartes", dict(why.most_common()))


# ---- COROS : traces de l'auteur ----

def _read_fit(path):
    import fitdecode
    pts = []
    with fitdecode.FitReader(path) as fr:
        for frame in fr:
            if not (isinstance(frame, fitdecode.FitDataMessage) and frame.name == "record"):
                continue
            if not (frame.has_field("position_lat") and frame.has_field("position_long")):
                continue
            la, lo = frame.get_value("position_lat"), frame.get_value("position_long")
            if la is None or lo is None:
                continue
            ele = None
            for k in ("enhanced_altitude", "altitude"):
                if frame.has_field(k) and frame.get_value(k) is not None:
                    ele = float(frame.get_value(k))
                    break
            ts = frame.get_value("timestamp") if frame.has_field("timestamp") else None
            pts.append((lo * 180 / 2 ** 31, la * 180 / 2 ** 31, ele, ts))
    return pts


def _on_glacier(lonlat):
    from shapely.geometry import LineString
    from alpineroute.cost.glacier import find_rgi_shapefiles, load_and_clip_rgi
    xy = geo.to93(lonlat[:, 0], lonlat[:, 1])
    b = {"xmin": xy[:, 0].min(), "ymin": xy[:, 1].min(), "xmax": xy[:, 0].max(), "ymax": xy[:, 1].max()}
    line = LineString(xy)
    for shp in find_rgi_shapefiles():
        gdf = load_and_clip_rgi(shp, b)
        if gdf is not None and len(gdf) and gdf.intersects(line).any():
            return True
    return False


def _write_gpx(pts, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="AlpineRoute"><trk><trkseg>\n')
        for lo, la, ele, ts in pts:
            e = f"<ele>{ele:.1f}</ele>" if ele is not None else ""
            t = f"<time>{ts.astimezone(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}</time>" if ts else ""
            f.write(f'<trkpt lat="{la:.6f}" lon="{lo:.6f}">{e}{t}</trkpt>\n')
        f.write("</trkseg></trk></gpx>\n")


def cmd_coros(refset_dir):
    # manifeste prive : jamais dans le depot (dates et lieux des sorties de l'auteur)
    priv = geo.private_couples_path(refset_dir)
    couples = json.load(open(priv, encoding="utf-8")) if os.path.exists(priv) else []
    known = {c["source_file"] for c in couples}
    out_dir = os.path.join(refset_dir, "coros")
    os.makedirs(out_dir, exist_ok=True)
    nid = _next_id(couples)
    for fit in sorted(glob.glob(os.path.join(COROS_DIR, "*.fit"))):
        name = os.path.splitext(os.path.basename(fit))[0]
        rel = f"coros/{name}.gpx"
        if rel in known:
            continue
        pts = _read_fit(fit)
        if len(pts) < 10:
            print(name, ": pas de points GPS")
            continue
        zs = [p[2] for p in pts if p[2] is not None]
        if zs and max(zs) - min(zs) < 10:
            # altimetre muet (602 m partout sur les sorties 2025) : on ne garde pas une altitude fausse
            pts = [(lo, la, None, ts) for lo, la, _, ts in pts]
        _write_gpx(pts, os.path.join(refset_dir, rel))
        # relu comme les autres traces (memes index de points)
        a = geo.read_gpx(os.path.join(refset_dir, rel))
        lonlat = a[:, :2]
        t = np.array([p[3].timestamp() if p[3] else np.nan for p in pts], float)
        activity = name.split("_")[-1]
        # trail = allure de course (geometrie seulement) ; trace qui touche un glacier RGI = alpi
        cl = "autre" if activity == "trail" else "alpinisme" if _on_glacier(lonlat) else "rando"
        zone = "coros"
        for i0, i1, kind in legs(lonlat):
            c = _couple(nid, lonlat, i0, i1, t, zone=zone, classe=cl, pair_type=kind, source="coros",
                        licence="auteur (calibration seulement, hors produit)", publiable=False,
                        url=None, date=name[:10], source_file=rel)
            couples.append(c)
            nid += 1
            print(c["id"], name, kind, c["ref_len_m"], "m", "coeur" if c["coeur"] else "")
    with open(priv, "w", encoding="utf-8", newline="\n") as f:
        json.dump(couples, f, ensure_ascii=False, indent=1)
    print(f"{len(couples)} couples au total")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("c2c")
    p.add_argument("--per-class", type=int, default=12)
    sub.add_parser("coros")
    p = sub.add_parser("control")
    p.add_argument("--fetch", action="store_true", help="telecharger d'abord les topos manquants")
    a = ap.parse_args(argv)
    if a.cmd == "c2c":
        cmd_c2c(a.per_class, geo.REFSET_DIR)
    elif a.cmd == "coros":
        cmd_coros(geo.REFSET_DIR)
    else:
        if a.fetch:
            fetch_control(geo.REFSET_DIR)
        cmd_control(geo.REFSET_DIR)


if __name__ == "__main__":
    main()
