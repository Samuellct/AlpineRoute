# graphe GPX overlay -- reseau topologique des traces indexees
# connecte au reseau OSM via portails Valhalla
# recherche par corridor (pas par rayon autour start/end)

import math
import logging
import threading
from dataclasses import dataclass, replace
from typing import Optional

import networkx as nx
import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString, Point

from alpineroute.config import (
    GPX_CROSSING_M, GPX_LOOSE_M, GPX_MIN_USE_M, GPX_ON_TRACE_M, GPX_SIMPLIFY_M, GPX_TRIES, JUNCTION_RADIUS_M, GPX_MERGE_TOLERANCE_M,
    GPX_PORTAL_SNAP_M, GPX_CORRIDOR_RATIO, GPX_CORRIDOR_MIN_M,
    GPX_ROUTE_TRAIL_COST, TRAIL_COST_RANGE, TRAIL_PREFERENCE, VARIANT_MAX_SLOWDOWN, VARIANT_MIN_SHARE,
)
from alpineroute.cost.surface import FLAT_S_PER_M, hillslope_factor
from alpineroute.dem.edition import sample_line
from alpineroute.routing.engine import MIN_PACE, pace
from alpineroute.routing.summary import CHORD_M, STEP_M, nearby_trails
from alpineroute.utils import haversine_km, l93_to_wgs84, wgs84_to_l93
from alpineroute.alpine.routes import gpx_path, load_gpx
from alpineroute.alpine.imports import message
from alpineroute.alpine.index import load_index

logger = logging.getLogger(__name__)

# ---- reseau courant ----
# objet fige, construit en entier puis publie d'une seule affectation : un calcul garde
# sa copie du debut a la fin, un rechargement ne le melange jamais avec un autre graphe

@dataclass(frozen=True)
class GpxNetwork:
    graph: nx.DiGraph                   # jamais modifie apres construction
    node_coords: dict                   # node_id -> (lat, lon, alt)
    portals: Optional[tuple] = None     # None = pas encore detectes (Valhalla requis)
    drawn: object = None                # traces dessinees, en une geometrie L93


_network: Optional[GpxNetwork] = None
_lock = threading.Lock()


def current_network():
    return _network


def set_network(net):
    global _network
    with _lock:
        _network = net


# ---- helpers ----

def _point_to_segment_dist_m(plat, plon, lat1, lon1, lat2, lon2):
    """Distance perpendiculaire d'un point a un segment [A,B] en metres.
    Utilise une projection cartesienne locale (suffisant pour <100km)."""
    mid_lat = math.radians((lat1 + lat2) / 2)
    cos_lat = math.cos(mid_lat)
    # conversion en metres relatifs au point A
    ax, ay = 0.0, 0.0
    bx = (lon2 - lon1) * cos_lat * 111320
    by = (lat2 - lat1) * 111320
    px = (plon - lon1) * cos_lat * 111320
    py = (plat - lat1) * 111320

    # projection sur le segment
    seg_len_sq = bx * bx + by * by
    if seg_len_sq < 1e-6:
        return math.sqrt(px * px + py * py), 0.0

    t = (px * bx + py * by) / seg_len_sq
    t = max(0, min(1, t))
    proj_x = ax + t * bx
    proj_y = ay + t * by
    return math.sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2), t


# ---- construction du graphe ----

@dataclass
class _Trace:
    entry: dict
    line: LineString        # L93, simplifiee
    gps_z: np.ndarray       # altitude GPS a chaque sommet de line, nan si absente
    cuts: list              # [(m depuis le depart, cle du noeud)]


def _key(x, y):
    # deux croisements a moins d'un metre : le meme noeud
    return round(float(x)), round(float(y))


def _load_traces(entry, gpx_dir=None):
    """Un morceau de trace par suite de points sans trou."""
    parts = load_gpx(gpx_path(entry["gpx_file"], gpx_dir), entry.get("origin") != "recorded") or []
    return [t for t in (_trace(entry, p) for p in parts) if t is not None]


def _trace(entry, points):
    lat, lon, z = (np.array([np.nan if v is None else v for v in c], float) for c in zip(*points))
    xy = np.c_[wgs84_to_l93(lon, lat)]
    keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 0.01]
    xy, z = xy[keep], z[keep]
    if len(xy) < 2:
        return None
    line = LineString(xy).simplify(GPX_SIMPLIFY_M)
    at = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    # la ligne simplifiee est un peu plus courte : z relu par abscisse relative
    v = shapely.line_locate_point(line, shapely.points(line.coords))
    ok = np.isfinite(z)
    gps_z = np.interp(v / line.length, at[ok] / at[-1], z[ok]) if ok.any() else np.full(len(v), np.nan)
    return _Trace(entry, line, gps_z, [])


def _cut(trace, point):
    """Pose un noeud sur la trace, au plus pres de point. -> cle"""
    at = trace.line.project(point)
    p = trace.line.interpolate(at)
    key = _key(p.x, p.y)
    trace.cuts.append((at, key))
    return key


def _node_traces(traces):
    """Noeuds aux croisements (entre traces et d'une trace avec elle-meme) et aux extremites
    qui touchent une autre trace."""
    segs, owner, rank = [], [], []
    for i, t in enumerate(traces):
        c = np.asarray(t.line.coords)
        segs.append(shapely.linestrings(np.stack([c[:-1], c[1:]], axis=1)))
        owner.append(np.full(len(c) - 1, i))
        rank.append(np.arange(len(c) - 1))
    segs, owner, rank = (np.concatenate(v) for v in (segs, owner, rank))
    tree = shapely.STRtree(segs)

    a, b = tree.query(segs, predicate="intersects")
    pairs = (a < b) & ~((owner[a] == owner[b]) & (np.abs(rank[a] - rank[b]) <= 1))
    a, b = a[pairs], b[pairs]
    for i, j, hit in zip(a, b, shapely.intersection(segs[a], segs[b])):
        # deux segments superposes se touchent sur une ligne : un noeud a chaque bout
        for x, y in shapely.get_coordinates(hit):
            p = Point(x, y)
            key = _cut(traces[owner[i]], p)
            traces[owner[j]].cuts.append((traces[owner[j]].line.project(p), key))

    for i, t in enumerate(traces):
        for at, seg_rank in ((0.0, 0), (t.line.length, len(t.line.coords) - 2)):
            p = t.line.interpolate(at)
            near = tree.query(p, predicate="dwithin", distance=GPX_MERGE_TOLERANCE_M)
            # pas ses propres segments voisins, sauf l'autre bout d'une boucle
            near = [k for k in near if owner[k] != i or abs(rank[k] - seg_rank) * t.line.length
                    > 3 * GPX_MERGE_TOLERANCE_M * len(t.line.coords)]
            if near:
                k = min(near, key=lambda k: segs[k].distance(p))
                t.cuts.append((at, _cut(traces[owner[k]], p)))


def _cross_trails(trace):
    """Noeuds la ou un sentier OSM croise la trace, un tous les GPX_CROSSING_M au plus. -> cles
    Rien a demander au moteur : la couche des sentiers et ses tuiles viennent du meme extrait."""
    trails = nearby_trails(np.asarray(trace.line.coords))
    if trails is None or not len(trails):
        return []
    hits = shapely.get_coordinates(shapely.intersection(trails.geometry.values, trace.line))
    keys, last = [], -np.inf
    for at in np.sort(shapely.line_locate_point(trace.line, shapely.points(hits))) if len(hits) else []:
        if at - last >= GPX_CROSSING_M:
            keys.append(_cut(trace, trace.line.interpolate(at)))
            last = at
    return keys


def _smooth(z, n):
    pad = np.pad(z, n // 2, mode="edge")
    return np.convolve(pad, np.ones(n) / n, mode="valid")[:len(z)]


def _walk_times(trace, trail_cost):
    """Relief et durees cumulees (s) le long d'une trace, a l'aller et au retour.
    -> (abscisses, altitudes, aller, retour)"""
    line = trace.line
    s = np.linspace(0, line.length, max(int(line.length / STEP_M), 1) + 1)
    xy = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    at = shapely.line_locate_point(line, shapely.points(line.coords))
    z = np.interp(s, at, trace.gps_z)
    relief = sample_line(xy)
    slope = np.zeros(len(s))
    if relief is not None:
        z = np.where(np.isfinite(relief["dem"]), relief["dem"], z)
        slope = np.nan_to_num(relief["slope"])
    # pente de marche lue sur une cinquantaine de metres, comme pour la duree affichee
    n = min(int(CHORD_M / STEP_M) | 1, len(s) - 1 + len(s) % 2)
    grade = np.nan_to_num(np.diff(_smooth(z, n)) / np.diff(s))
    flat = np.diff(s) * FLAT_S_PER_M * trail_cost * hillslope_factor((slope[1:] + slope[:-1]) / 2, on_trail=True)
    go, back = (np.r_[0, np.cumsum(flat * [pace(k * g) for g in grade])] for k in (1, -1))
    return s, z, go, back


def _trail_cost(entry):
    cost = GPX_ROUTE_TRAIL_COST if entry["type"] == "route" else entry.get("trail_cost") or TRAIL_PREFERENCE
    return min(max(cost, TRAIL_COST_RANGE[0]), TRAIL_COST_RANGE[1])


def build_gpx_graph(entries, gpx_dir=None):
    """Graphe oriente des traces : un noeud par sommet et par croisement, poids en secondes de marche
    (vitesses du modele x trail_cost). -> (nx.DiGraph, {noeud: (lat, lon, alt)})"""
    traces = [t for e in entries for t in _load_traces(e, gpx_dir)]
    G = nx.DiGraph()
    node_coords, ids = {}, {}
    crossed = []
    if traces:
        _node_traces(traces)
        crossed = [k for t in traces for k in _cross_trails(t)]

    for trace in traces:
        cost = _trail_cost(trace.entry)
        s, z, go, back = _walk_times(trace, cost)
        verts = np.asarray(trace.line.coords)
        at = shapely.line_locate_point(trace.line, shapely.points(verts))
        cuts = dict(trace.cuts)
        # un croisement pose tout pres d'un sommet le remplace
        stops = sorted([(v, None) for v in at if not any(abs(v - c) < 1 for c in cuts)] + list(cuts.items()))
        path = []
        for v, key in stops:
            p = trace.line.interpolate(v)
            key = key or _key(p.x, p.y)
            if key not in ids:
                nid = ids[key] = len(ids)
                x, y = (p.x, p.y) if key == _key(p.x, p.y) else key
                lon, lat = l93_to_wgs84(x, y)
                alt = float(np.interp(v, s, z))
                node_coords[nid] = (lat, lon, alt if np.isfinite(alt) else None)
                G.add_node(nid)
            path.append((v, ids[key]))
        for (v1, n1), (v2, n2) in zip(path[:-1], path[1:]):
            if n1 == n2:
                continue
            for u, w, clock in ((n1, n2, go), (n2, n1, back)):
                seconds = max(float(np.interp(v2, s, clock) - np.interp(v1, s, clock)), 0.01)
                # deux traces entre les memes noeuds : la plus rapide reste
                if not G.has_edge(u, w) or seconds < G[u][w]["weight"]:
                    G.add_edge(u, w, weight=seconds, trail_cost=cost, gpx_source=trace.entry["gpx_file"],
                               entry_type=trace.entry["type"], grade=trace.entry.get("grade"),
                               segment_type=trace.entry.get("segment_type"))
    G.graph["crossings"] = sorted({ids[k] for k in crossed if k in ids})
    return G, node_coords


def neighbors_count(graph, n):
    """Branches qui partent d'un noeud (l'aller et le retour comptent pour une)."""
    return len(set(graph.successors(n)) | set(graph.predecessors(n)))


# ---- portails Valhalla (lazy) ----

def _ensure_portals(net):
    """Detection lazy des portails sur net. Republie net avec ses portails seulement s'il est
    encore le reseau courant (sinon un rechargement est passe pendant la detection)."""
    if net is None or net.portals is not None:
        return net

    from alpineroute.routing.network import valhalla_available
    if not valhalla_available():   # ne leve jamais
        logger.info("gpx portals: Valhalla indisponible, retry plus tard")
        return net

    portals, complete = _detect_portals(net.graph, net.node_coords)
    ready = replace(net, portals=tuple(portals))
    if not complete:
        # le moteur est tombe en route : ce calcul fait avec, le suivant recommence
        logger.warning("gpx portals: moteur muet en route, rien de garde")
        return ready
    global _network
    with _lock:
        cur = _network
        if cur is net:
            _network = ready
        elif cur is not None and cur.graph is net.graph and cur.portals is not None:
            return cur  # un autre calcul a detecte les portails du meme graphe en meme temps
        else:
            logger.info("gpx portals: graphe recharge pendant la detection, rien de publie")
    logger.info("gpx portals: %d detectes sur %d candidats",
                len(ready.portals), _count_portal_candidates(net.graph))
    return ready


def _count_portal_candidates(graph):
    """Compte les noeuds candidats portail (pour le log)."""
    return sum(1 for n in graph.nodes()
               if neighbors_count(graph, n) not in (0, 2))


def _detect_portals(graph, node_coords):
    """Portails GPX-OSM via valhalla_locate. -> (portails, faux si le moteur n'a pas repondu a tout)"""
    from alpineroute.routing.network import valhalla_locate, parse_locate_snap

    # sur le sentier : le point d'entree est deja connu
    known = graph.graph.get("crossings", [])
    portals = [{"node_id": n, "gpx_coords": node_coords[n][:2], "osm_coords": node_coords[n][:2], "snap_m": 0.0} for n in known]
    complete, candidates = True, set()
    for n in graph.nodes():
        if neighbors_count(graph, n) not in (0, 2):
            candidates.add(n)

    for nid in candidates.difference(known):
        lat, lon, alt = node_coords[nid]
        loc = valhalla_locate((lat, lon))
        if loc is None:
            complete = False
        snap_pt = parse_locate_snap(loc)
        if snap_pt is None:
            logger.debug("portal candidat node=%d (%.5f,%.5f): locate echec",
                         nid, lat, lon)
            continue

        snap_m = 1000 * haversine_km(lat, lon, snap_pt[0], snap_pt[1])
        if snap_m <= GPX_PORTAL_SNAP_M:
            portals.append({
                "node_id": nid,
                "gpx_coords": (lat, lon),
                "osm_coords": snap_pt,
                "snap_m": round(snap_m, 1),
            })
            logger.debug("portal OK node=%d snap=%.0fm", nid, snap_m)
        else:
            logger.debug("portal trop loin node=%d snap=%.0fm > %.0fm",
                         nid, snap_m, GPX_PORTAL_SNAP_M)

    return portals, complete


# ---- recherche par corridor ----

def _portals_in_corridor(portals, start_wgs84, end_wgs84):
    """Trouve les portails dans un corridor autour de la ligne start-end.
    Largeur corridor = GPX_CORRIDOR_RATIO * distance, min GPX_CORRIDOR_MIN_M."""
    if not portals:
        return []

    lat1, lon1 = start_wgs84
    lat2, lon2 = end_wgs84
    route_dist_m = 1000 * haversine_km(lat1, lon1, lat2, lon2)
    corridor_width = max(GPX_CORRIDOR_MIN_M, route_dist_m * GPX_CORRIDOR_RATIO)

    result = []
    for p in portals:
        plat, plon = p["gpx_coords"]
        dist_and_t = _point_to_segment_dist_m(plat, plon, lat1, lon1, lat2, lon2)
        perp_dist, t = dist_and_t
        # accepter les portails legerement avant/apres la ligne (-0.3 a 1.3)
        if perp_dist <= corridor_width and -0.3 <= t <= 1.3:
            result.append({**p, "_perp_dist": perp_dist, "_t": t})

    logger.info("corridor search: route_dist=%.0fm, corridor=%.0fm, "
                "%d/%d portails dans le corridor",
                route_dist_m, corridor_width, len(result), len(portals))
    return result


# ---- entrees et sorties ----

def _step_onto(net, point):
    """Pose un noeud sur la trace au plus pres de point. -> (reseau copie, noeud, distance en m)"""
    G, coords = net.graph, net.node_coords
    edges = [(u, v) for u, v in G.edges if u < v or not G.has_edge(v, u)]
    xy = {n: wgs84_to_l93(c[1], c[0]) for n, c in coords.items()}
    lines = shapely.linestrings(np.array([[xy[u], xy[v]] for u, v in edges], float))
    here = Point(wgs84_to_l93(point[1], point[0]))
    d = shapely.distance(lines, here)
    i = int(d.argmin())
    if d[i] > JUNCTION_RADIUS_M:
        return net, None, float(d[i])
    (u, v), at = edges[i], shapely.line_locate_point(lines[i], here, normalized=True)
    for n, near in ((u, at * lines[i].length), (v, (1 - at) * lines[i].length)):
        if near < 1:
            return net, n, float(d[i])
    new = max(coords) + 1
    a, b = coords[u], coords[v]
    lon, lat = l93_to_wgs84(*shapely.get_coordinates(lines[i].interpolate(at, normalized=True))[0])
    z = None if a[2] is None or b[2] is None else a[2] + at * (b[2] - a[2])
    G = G.copy()
    for s, e, f in ((u, v, at), (v, u, 1 - at)):
        if G.has_edge(s, e):
            edge = G[s][e]
            G.add_edge(s, new, **{**edge, "weight": edge["weight"] * f})
            G.add_edge(new, e, **{**edge, "weight": edge["weight"] * (1 - f)})
            G.remove_edge(s, e)
    return replace(net, graph=G, node_coords={**coords, new: (float(lat), float(lon), z)}), new, float(d[i])


def _ways(net, portals, point, on_trace, reach, ride):
    """Noeuds ou l'on rejoint la trace depuis point (ou d'ou on le gagne) -> {noeud: (secondes, portail, km par le reseau)}
    A pied, tout de suite si on est dessus ; par le reseau, aux portails."""
    out = {}

    def add(n, seconds, portal, km=0.0):
        if np.isfinite(seconds) and (n not in out or seconds < out[n][0]):
            out[n] = float(seconds), portal, float(km)
    node, d = on_trace
    if node is not None and d <= GPX_ON_TRACE_M:
        add(node, d * FLAT_S_PER_M, None)
    if reach is not None:
        for n, (lat, lon, _) in net.node_coords.items():
            rc = reach.cell((lat, lon))
            if rc is not None:
                add(n, reach.seconds[rc], None)
    asked = ride([p["osm_coords"] for p in portals]) if portals else None
    if asked is None:       # pas de moteur pour les departager : a vol d'oiseau, au pas
        km = [haversine_km(*point, *p["gpx_coords"]) for p in portals]
        asked = [1000 * d * FLAT_S_PER_M for d in km], km
    for p, t, d in zip(portals, *asked):
        add(p["node_id"], t, p, d)
    return out


def _portal(net, node, portal):
    at = net.node_coords[node][:2]
    return portal or {"node_id": node, "gpx_coords": at, "osm_coords": at, "snap_m": 0.0}


def _all_times(net, sources, backward=False):
    """Durees reelles (s) le long des traces depuis chaque source. Le poids du graphe compte la preference, pas elle."""
    index = {n: i for i, n in enumerate(net.node_coords)}
    e = [(index[u], index[v], d["weight"] / d["trail_cost"]) for u, v, d in net.graph.edges(data=True)]
    u, v, w = zip(*e)
    if backward:
        u, v = v, u
    m = csr_matrix((w, (u, v)), shape=(len(index), len(index)))
    return index, dijkstra(m, indices=[index[s] for s in sources])


# ---- routage via le graphe GPX ----

def near_a_trace(start_wgs84, end_wgs84):
    """Une trace passe-t-elle dans le couloir ? Sinon rien d'autre n'est calcule ni demande."""
    net = _ensure_portals(_network)
    if net is None or net.graph.number_of_edges() == 0:
        return False
    if _portals_in_corridor(net.portals or (), start_wgs84, end_wgs84):
        return True
    xy = np.array([wgs84_to_l93(c[1], c[0]) for c in net.node_coords.values()])
    return any(np.hypot(*(xy - wgs84_to_l93(p[1], p[0])).T).min() <= JUNCTION_RADIUS_M for p in (start_wgs84, end_wgs84))


def route_via_gpx(start_wgs84, end_wgs84, walk_in=None, walk_out=None, ride_in=lambda to: None, ride_out=lambda to: None,
                  best_s=np.inf):
    """Passages par une trace GPX du couloir, du plus rapide au moins rapide, GPX_TRIES au plus.
    walk_in, walk_out : ce qu'on atteint a pied autour des deux points (junction.Reach), None sans relief
    best_s : duree par le reseau seul. Un passage qui ne peut ni faire mieux ni servir de variante n'est pas propose
    ride_in, ride_out(points) : (secondes, km) par le reseau du depart a chacun, de chacun a l'arrivee ; None si inconnu
    -> [dict coords/portails/stats/coverage] ; coverage "partial" : un seul bout de la trace est relie"""
    # une seule lecture du reseau courant : tout le calcul travaille sur cette copie
    net = _ensure_portals(_network)
    if net is None or net.graph.number_of_edges() == 0:
        return []
    corridor = _portals_in_corridor(net.portals or (), start_wgs84, end_wgs84)
    net, first, d1 = _step_onto(net, start_wgs84)
    net, last, d2 = _step_onto(net, end_wgs84)
    ways_in = _ways(net, corridor, start_wgs84, (first, d1), walk_in, ride_in)
    ways_out = _ways(net, corridor, end_wgs84, (last, d2), walk_out, ride_out)
    direct_s = 1000 * haversine_km(*start_wgs84, *end_wgs84) * FLAT_S_PER_M
    ways_in, ways_out = (_within(net, w, p, VARIANT_MAX_SLOWDOWN * best_s) for w, p in ((ways_in, start_wgs84), (ways_out, end_wgs84)))
    least = max(GPX_MIN_USE_M * FLAT_S_PER_M, 0.05 * direct_s)
    found = _full(net, ways_in, ways_out, least, best_s) if ways_in and ways_out else []
    if not found:
        found = _partial(net, ways_in, ways_out, start_wgs84, end_wgs84, least, best_s)
    for r in found:
        logger.info("route_via_gpx: %s, %.2f km de trace via %s", r["coverage"], r["distance_km"], r["gpx_sources"])
    return found


def _fly_s(a, b):
    """Duree la plus courte possible d'un point a l'autre."""
    return 1000 * haversine_km(*a[:2], *b[:2]) * FLAT_S_PER_M * MIN_PACE


def _within(net, ways, point, limit_s):
    """Entrees que la limite de duree laisse possibles, avec leur duree la plus courte."""
    out = {n: (s, p, max(_fly_s(point, net.node_coords[n]), 1000 * km * FLAT_S_PER_M * MIN_PACE)) for n, (s, p, km) in ways.items()}
    return {n: w for n, w in out.items() if w[2] <= limit_s}


def _hopeless(quickest_s, along_s, best_s):
    """Trop long pour une variante, ou plus long que le reseau et la trace n'en fait pas la moitie."""
    return (quickest_s > VARIANT_MAX_SLOWDOWN * best_s) | ((quickest_s > best_s) & (along_s < VARIANT_MIN_SHARE * quickest_s))


def _full(net, ways_in, ways_out, least, best_s):
    """Entree et sortie choisies ensemble, par duree totale."""
    ins, outs = list(ways_in), list(ways_out)
    index, along = _all_times(net, ins)
    along = along[:, [index[n] for n in outs]]
    total = np.array([ways_in[n][0] for n in ins])[:, None] + along + np.array([ways_out[n][0] for n in outs])
    fastest = np.array([ways_in[n][2] for n in ins])[:, None] + along + np.array([ways_out[n][2] for n in outs])
    total[~(along >= least) | _hopeless(fastest, along, best_s)] = np.inf
    best, out, kept = None, [], []
    for i in np.argsort(total, axis=None):
        a, b = np.unravel_index(i, total.shape)
        if not np.isfinite(total[a, b]) or len(out) == GPX_TRIES or (best and total[a, b] > 1.1 * best):
            break
        ends = [net.node_coords[n][:2] for n in (ins[a], outs[b])]
        # a cote d'une paire deja prise : ce serait refaire le meme calcul
        if any(max(1000 * haversine_km(*p, *q) for p, q in zip(ends, k)) < GPX_MIN_USE_M for k in kept):
            continue
        kept.append(ends)
        best = best or total[a, b]
        path = nx.shortest_path(net.graph, ins[a], outs[b], weight="weight")
        out.append(_build_gpx_result(net, path, _portal(net, ins[a], ways_in[ins[a]][1]),
                                     _portal(net, outs[b], ways_out[outs[b]][1]), "full"))
    return out


def _partial(net, ways_in, ways_out, start, end, least, best_s):
    """Un seul bout relie : la trace avance vers l'autre point, le reste se fera hors sentier."""
    nodes = list(net.node_coords)
    direct_m = 1000 * haversine_km(*start, *end)
    best = None
    for ways, goal, backward in ((ways_in, end, False), (ways_out, start, True)):
        if not ways:
            continue
        left = np.array([1000 * haversine_km(*net.node_coords[n][:2], *goal) for n in nodes])
        near = list(ways)
        index, along = _all_times(net, near, backward)
        for k, n in enumerate(near):
            reached = np.where(np.isfinite(along[k]), left, np.inf)
            far = int(reached.argmin())
            useful = (left[index[n]] - reached[far]) / max(direct_m, 1)
            quickest = ways[n][2] + along[k][far] + _fly_s(net.node_coords[nodes[far]], goal)
            if along[k][far] >= least and useful > 0.05 and not _hopeless(quickest, along[k][far], best_s):
                # la trace qui rapproche le plus, puis la plus vite rejointe
                rank = (round(reached[far], -2), ways[n][0] + along[k][far])
                if best is None or rank < best[0]:
                    best = rank, n, nodes[far], backward, reached[far], ways[n][1]
    if best is None:
        return []
    _, node, far, backward, left_m, portal = best
    at = net.node_coords[far][:2]
    if backward:
        r = _build_gpx_result(net, nx.shortest_path(net.graph, far, node, weight="weight"), None, _portal(net, node, portal), "partial")
        return [{**r, "gpx_entry_wgs84": at, "remaining_m": round(left_m), "direction": "reverse"}]
    r = _build_gpx_result(net, nx.shortest_path(net.graph, node, far, weight="weight"), _portal(net, node, portal), None, "partial")
    return [{**r, "gpx_exit_wgs84": at, "remaining_m": round(left_m), "direction": "forward"}]


def _build_gpx_result(net, path_nodes, entry_portal, exit_portal, coverage):
    """Construit le dict resultat depuis un chemin dans le graphe."""
    coords = []
    dist_total = 0.0
    dplus = 0.0
    dminus = 0.0
    gpx_sources = set()
    parts = []      # par trace suivie : km, cotation, type
    origins = ["gpx"] * len(path_nodes)

    for i, nid in enumerate(path_nodes):
        c = net.node_coords[nid]
        coords.append(c)
        if i > 0:
            prev = net.node_coords[path_nodes[i - 1]]
            dist_total += 1000 * haversine_km(prev[0], prev[1], c[0], c[1])
            if c[2] is not None and prev[2] is not None:
                dz = c[2] - prev[2]
                if dz > 0:
                    dplus += dz
                else:
                    dminus += abs(dz)
            edge_data = net.graph.get_edge_data(path_nodes[i - 1], nid)
            if edge_data and "gpx_source" in edge_data:
                gpx_sources.add(edge_data["gpx_source"])
                part = {"source": edge_data["gpx_source"], "grade": edge_data.get("grade"),
                        "segment_type": edge_data.get("segment_type")}
                if part["segment_type"] == "via_ferrata":
                    origins[i] = "via_ferrata"
                if parts and parts[-1]["source"] == part["source"]:
                    parts[-1]["to_km"] = dist_total / 1000
                else:
                    before = parts[-1]["to_km"] if parts else 0.0
                    parts.append({"from_km": before, "to_km": dist_total / 1000, **part})

    return {
        "gpx_coords": coords,
        "entry_portal": entry_portal,
        "exit_portal": exit_portal,
        "coverage": coverage,
        "distance_km": round(dist_total / 1000, 2),
        "dplus_m": round(dplus),
        "dminus_m": round(dminus),
        "gpx_sources": sorted(gpx_sources),
        "parts": parts,
        "origins": origins,
    }


# ---- rebuild / cache management ----

def build_gpx_network(entries=None):
    """Construit un GpxNetwork complet, sans le publier (portails detectes plus tard)."""
    if entries is None:
        entries = load_index()
    graph, nc = build_gpx_graph(entries)
    drawn = [t.line for e in entries if e.get("origin") == "drawn" for t in _load_traces(e)]
    return GpxNetwork(graph=graph, node_coords=nc, drawn=shapely.multilinestrings(drawn) if drawn else None)


def loose_ends(entries):
    """Bouts de trace proches d'une autre mais trop loin pour y etre raccordes. -> messages d'import"""
    traces, out = [t for e in entries for t in _load_traces(e)], []
    for t in traces:
        for p in (Point(t.line.coords[0]), Point(t.line.coords[-1])):
            near = [(o.line.distance(p), o.entry["gpx_file"]) for o in traces if o.entry is not t.entry]
            d, other = min(near, default=(np.inf, None))
            if GPX_MERGE_TOLERANCE_M < d <= GPX_LOOSE_M:
                out.append(message("loose", file=t.entry["gpx_file"], m=round(d), other=other, limit=GPX_MERGE_TOLERANCE_M))
    return out


def rebuild_gpx_graph(entries=None, network=None):
    """Reconstruit (ou prend network deja construit) et publie le graphe GPX."""
    net = network if network is not None else build_gpx_network(entries)
    set_network(net)
    graph = net.graph

    n_comp = nx.number_weakly_connected_components(graph) if len(graph) > 0 else 0

    # log les traces chargees
    trace_files = set()
    for _, _, d in graph.edges(data=True):
        trace_files.add(d.get("gpx_source", "?"))
    logger.info("gpx graph rebuilt: %d nodes, %d edges, %d composantes, "
                "traces: %s", graph.number_of_nodes(), graph.number_of_edges(),
                n_comp, sorted(trace_files))

    info = {
        "n_nodes": graph.number_of_nodes(),
        "n_edges": graph.number_of_edges(),
        "n_components": n_comp,
        "traces": sorted(trace_files),
    }
    return info


# ---- temps ----

def _estimate_tobler_time(coords_list):
    """Estimation Tobler rapide depuis les coords (lat,lon,alt)."""
    total_s = 0.0
    for i in range(1, len(coords_list)):
        lat1, lon1, alt1 = coords_list[i - 1]
        lat2, lon2, alt2 = coords_list[i]
        d = 1000 * haversine_km(lat1, lon1, lat2, lon2)
        if d < 0.1:
            continue
        # sans altitude on compte le pas a plat
        slope = 0.0 if alt1 is None or alt2 is None else (alt2 - alt1) / d
        # Tobler (1993)
        speed_ms = 1.667 * math.exp(-3.5 * abs(slope + 0.05))
        if speed_ms < 0.01:
            speed_ms = 0.01
        total_s += d / speed_ms
    return total_s / 3600
