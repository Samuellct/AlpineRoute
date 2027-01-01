# neige vue par Sentinel-2 : ce qu'elle dit des couples du banc, et ce qu'en disent les sorties datees
#   python -m bench.snow_image fetch     # images de juillet 2026, puis celles des sorties d'ete (camptocamp), sur D:
#   python -m bench.snow_image measure   # -> results/snow_image.json, parts et comptes seulement, aucune geometrie
# la regle par mois, l'image seule et leurs melanges sont juges sur les memes altitudes des memes sorties

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np
import rasterio
from rasterio.transform import from_origin

from alpineroute.config import SNOW_LIKELY_ABOVE_M
from alpineroute.dem.edition import component, file_path
from alpineroute.snow import scenes
from bench import geo, snow

DIR = os.environ.get("ALPINEROUTE_SNOW_IMAGE_DIR", "D:/CodingData/AlpineRoute/bench/neige_image")
DAYS = ("2026-07-04", "2026-07-12", "2026-07-24")
MONTHS = (6, 7, 8, 9)
NEAR_M = 1500           # sans trace, on regarde autour du point de la sortie
BAND_M = 100
LOOK_DAYS = 10         # image cherchee jusque-la avant la sortie
MIN_SEEN = 0.2          # part visible en dessous de laquelle l'image ne dit rien
SNOW_SHARE = 0.2        # neige des qu'un cinquieme de ce qui se voit est blanc


def _dem20():
    """Relief a 20 m du massif, garde a cote des images."""
    path = os.path.join(DIR, "dem20.npy")
    if os.path.exists(path):
        return np.load(path)
    (x0, _, _, y1), _, shape = scenes.grid()
    out = np.full(shape, np.nan, np.float32)
    n = 1000 // scenes.GRID_M
    for key in component("mnt")["tiles"]:
        tx, ty = (int(v) * 1000 for v in key.split("-"))
        r, c = (y1 - ty) // scenes.GRID_M, (tx - x0) // scenes.GRID_M
        if 0 <= r < shape[0] and 0 <= c < shape[1]:
            with rasterio.open(file_path(f"mnt/{key}_dem.tif")) as ds:
                z = ds.read(1, out_shape=(n, n), resampling=rasterio.enums.Resampling.average, masked=True)
            out[r:r + n, c:c + n] = z.filled(np.nan).astype(np.float32)
    np.save(path, out)
    return out


def _outings():
    """Sorties d'ete qui parlent de neige. -> [(id, jour, lecture, points L93, tracee)]"""
    (x0, y0, x1, y1), *_ = scenes.grid()
    out = []
    for m in MONTHS:
        for i in sum(snow._draw(m), []):
            if not os.path.exists(snow._path(f"{i}.json")):
                continue
            with open(snow._path(f"{i}.json"), encoding="utf-8") as f:
                doc = json.load(f)
            said = snow.read(doc)
            if said is None:
                continue
            line = json.loads(doc["geometry"].get("geom_detail") or "null")
            if line:
                parts = line["coordinates"] if line["type"] == "MultiLineString" else [line["coordinates"]]
                pts = np.array([p[:2] for part in parts for p in part], float)
            else:
                pts = np.array([json.loads(doc["geometry"]["geom"])["coordinates"][:2]], float)
            xy = np.c_[_MERC(pts)]
            inside = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
            if inside.mean() > 0.5:
                out.append((i, date.fromisoformat(doc["date_start"]), said, xy[inside], bool(line)))
    return out


def _MERC(pts):
    from pyproj import Transformer
    return Transformer.from_crs(3857, 2154, always_xy=True).transform(pts[:, 0], pts[:, 1])


def _around(xy, traced):
    """Fenetre de la grille du massif autour de la sortie. -> (ligne, colonne, transform, forme, masque)"""
    (x0, _, _, y1), _, shape = scenes.grid()
    g, pad = scenes.GRID_M, 100 if traced else NEAR_M
    c0, r0 = (int(max(v // g, 0)) for v in (xy[:, 0].min() - pad - x0, y1 - xy[:, 1].max() - pad))
    c1, r1 = int(min((xy[:, 0].max() + pad - x0) // g + 1, shape[1])), int(min((y1 - xy[:, 1].min() + pad) // g + 1, shape[0]))
    mask = np.ones((r1 - r0, c1 - c0), bool)
    if traced:
        mask[:] = False
        xy = geo.densify(xy, 10.0) if len(xy) > 1 else xy
        r, c = ((y1 - xy[:, 1]) // g).astype(int) - r0, ((xy[:, 0] - x0) // g).astype(int) - c0
        ok = (r >= 0) & (r < mask.shape[0]) & (c >= 0) & (c < mask.shape[1])
        mask[r[ok], c[ok]] = True
    return r0, c0, from_origin(x0 + c0 * g, y1 - r0 * g, g, g), mask.shape, mask


def _look(outing):
    """Derniere image de LOOK_DAYS au plus avant la sortie qui voit quelque chose, sur sa fenetre."""
    i, day, _, xy, traced = outing
    path = os.path.join(DIR, f"{i}.npz")
    if os.path.exists(path):
        return
    _, _, transform, shape, mask = _around(xy, traced)
    lon, lat = geo.to84(xy).T
    box = [float(v) for v in (lon.min() - 0.01, lat.min() - 0.01, lon.max() + 0.01, lat.max() + 0.01)]
    state, used = np.zeros(shape, np.uint8), ""
    try:
        days = scenes.search(box, day - timedelta(days=LOOK_DAYS), day)
        for d in sorted(days, reverse=True)[:3]:
            seen = scenes.read_day(days[d], (None, transform, shape))
            state = np.where(state == scenes.UNKNOWN, seen, state)
            used = used or d
            if (state[mask] != scenes.UNKNOWN).mean() > 0.6:
                break
    except Exception as e:
        print(i, repr(e)[:120], flush=True)
        return
    np.savez_compressed(path, state=state, day=used)


def fetch():
    os.makedirs(DIR, exist_ok=True)
    where, have = scenes.grid(), scenes.stored(DIR)
    forest = scenes._forest(*where)
    for d in DAYS:
        if date.fromisoformat(d) not in have:
            scenes.save(d, scenes.read_day(scenes.search(scenes._bbox_wgs84(where[0]), d, d)[d], where, forest), where[1], DIR)
    todo = _outings()
    print(len(todo), "sorties", flush=True)
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(_look, todo))


def _couples():
    """Part de chaque trace humaine du coeur enneigee, par jour : image, puis regle par mois."""
    dem, ((x0, _, _, y1), *_) = _dem20(), scenes.grid()
    rows, total = [], {}
    for c in geo.load_couples():
        if not c.get("coeur"):
            continue
        xy = geo.densify(geo.reference_xy(c), 10.0)
        r, k = ((y1 - xy[:, 1]) // scenes.GRID_M).astype(int), ((xy[:, 0] - x0) // scenes.GRID_M).astype(int)
        ok = (r >= 0) & (r < dem.shape[0]) & (k >= 0) & (k < dem.shape[1])
        if ok.mean() < 0.99:
            continue
        z = dem[r, k]
        likely = np.nan_to_num(z, nan=-1) >= SNOW_LIKELY_ABOVE_M[7]
        row = {"id": c["id"], "km": round(len(xy) / 100, 1), "rule_pct": round(100 * likely.mean())}
        for d in DAYS:
            with rasterio.open(os.path.join(DIR, d + ".tif")) as ds:
                s = ds.read(1)[r, k]
            final = likely | (s == scenes.SNOW)
            row[d] = [round(100 * v) for v in ((s == scenes.SNOW).mean(), (s == scenes.BARE).mean(), (s == scenes.UNKNOWN).mean(), final.mean())]
            total.setdefault(d, []).append((len(xy), *[x.sum() for x in (s == scenes.SNOW, s == scenes.BARE, s == scenes.UNKNOWN, final, likely)]))
        rows.append(row)
    sums = {d: [round(100 * v) for v in np.sum(t, axis=0)[1:] / np.sum(t, axis=0)[0]] for d, t in total.items()}
    return rows, sums


def _verdicts():
    """Par altitude dite par une sortie : (sortie, neige dite, image, regle, l'image ajoute, l'image remplace). image None : rien de visible"""
    dem, out = _dem20(), []
    for i, day, said, xy, traced in _outings():
        path = os.path.join(DIR, f"{i}.npz")
        if not os.path.exists(path):
            continue
        r0, c0, _, shape, mask = _around(xy, traced)
        state = np.load(path)["state"]
        z = dem[r0:r0 + shape[0], c0:c0 + shape[1]]
        for key in ("snow", "bare"):
            for alt in said[key]:
                s = state[mask & (np.abs(z - alt) <= BAND_M)]
                known = s != scenes.UNKNOWN
                seen = None if not len(s) or known.mean() < MIN_SEEN else bool((s[known] == scenes.SNOW).mean() >= SNOW_SHARE)
                rule = alt >= SNOW_LIKELY_ABOVE_M[day.month]
                white = len(s) > 0 and bool((s == scenes.SNOW).mean() >= SNOW_SHARE)
                hidden = not len(s) or bool((s != scenes.BARE).mean() >= SNOW_SHARE)
                out.append((i, key == "snow", seen, rule, rule or white, rule and hidden or white))
    return out


def _rates(rows, which):
    """Chaque sortie pese autant. -> neige dite et signalee, sans neige et signalee quand meme"""
    def share(snowy):
        by = {}
        for i, said, *flags in rows:
            if said is snowy:
                by.setdefault(i, []).append(flags[which])
        return [len(by), round(float(np.mean([np.mean(v) for v in by.values()])), 3) if by else None]
    return {"recall": share(True), "false_alarms": share(False)}


def measure():
    rows, sums = _couples()
    said = _verdicts()
    seen = [v for v in said if v[2] is not None]
    out = {"image": "Sentinel-2 L2A, neige a 20 m, parts en % de la longueur des traces humaines",
           "columns": ["neige vue", "sans neige", "inconnu", "signale, regle et image"], "days": list(DAYS),
           "all_couples": {"columns": ["neige vue", "sans neige", "inconnu", "signale, regle et image", "signale, regle seule"], **sums}, "couples": rows,
           "outings": {"read": len({v[0] for v in said}), "seen_by_image": len({v[0] for v in seen}),
                       "rule": _rates(said, 1), "image_adds": _rates(said, 2), "image_replaces": _rates(said, 3),
                       "where_image_sees": {"image": _rates(seen, 0), "rule": _rates(seen, 1)}}}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "snow_image.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("all_couples", "outings")}, ensure_ascii=False, indent=1), len(rows), "couples")


if __name__ == "__main__":
    {"fetch": fetch, "measure": measure}[sys.argv[1]]()
