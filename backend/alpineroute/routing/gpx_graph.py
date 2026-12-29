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
from shapely.geometry import LineString, Point

from alpineroute.config import (
    GPX_LOOSE_M, GPX_SIMPLIFY_M, GPX_MERGE_TOLERANCE_M,
    GPX_PORTAL_SNAP_M, GPX_CORRIDOR_RATIO, GPX_CORRIDOR_MIN_M,
    GPX_ROUTE_TRAIL_COST, TRAIL_COST_RANGE, TRAIL_PREFERENCE,
)
from alpineroute.cost.surface import FLAT_S_PER_M, hillslope_factor
from alpineroute.dem.edition import sample_line
from alpineroute.routing.engine import pace
from alpineroute.routing.summary import CHORD_M, STEP_M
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
    if traces:
        _node_traces(traces)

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

    portals, complete = [], True
    candidates = set()
    for n in graph.nodes():
        if neighbors_count(graph, n) not in (0, 2):
            candidates.add(n)

    for nid in candidates:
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


def _closest_gpx_node_to(target_wgs84, component_nodes, node_coords):
    """Trouve le noeud du graphe le plus proche du point cible
    dans un ensemble de noeuds."""
    lat, lon = target_wgs84
    best_nid = None
    best_dist = float("inf")
    for nid in component_nodes:
        nlat, nlon, _ = node_coords[nid]
        d = 1000 * haversine_km(lat, lon, nlat, nlon)
        if d < best_dist:
            best_dist = d
            best_nid = nid
    return best_nid, best_dist


# ---- routage via le graphe GPX ----

def route_via_gpx(start_wgs84, end_wgs84):
    """Tente de router via le graphe GPX.
    Recherche par corridor : portails le long de la ligne start-end.
    Supporte couverture partielle (un seul portail OSM).
    Return dict avec coords/portails/stats/coverage, ou None."""
    # une seule lecture du reseau courant : tout le calcul travaille sur cette copie
    net = _ensure_portals(_network)

    if net is None or net.graph.number_of_nodes() == 0:
        logger.info("route_via_gpx: pas de graphe GPX")
        return None

    if not net.portals:
        logger.info("route_via_gpx: aucun portail detecte")
        return None
    G, coords = net.graph, net.node_coords
    undirected = G.to_undirected(as_view=True)

    # chercher portails dans le corridor
    corridor = _portals_in_corridor(net.portals, start_wgs84, end_wgs84)
    if not corridor:
        logger.info("route_via_gpx: aucun portail dans le corridor")
        return None

    # trier: entry = portal le plus proche de start, exit = le plus proche de end
    by_start = sorted(corridor, key=lambda p: 1000 * haversine_km(
        start_wgs84[0], start_wgs84[1], p["gpx_coords"][0], p["gpx_coords"][1]))
    by_end = sorted(corridor, key=lambda p: 1000 * haversine_km(
        end_wgs84[0], end_wgs84[1], p["gpx_coords"][0], p["gpx_coords"][1]))

    # --- essai 1: couverture complete (2 portails connectes) ---
    for entry_p in by_start:
        for exit_p in by_end:
            if entry_p["node_id"] == exit_p["node_id"]:
                continue
            if nx.has_path(G, entry_p["node_id"], exit_p["node_id"]):
                path = nx.shortest_path(
                    G, entry_p["node_id"], exit_p["node_id"],
                    weight="weight")
                result = _build_gpx_result(net, path, entry_p, exit_p, "full")
                logger.info("route_via_gpx: FULL coverage, %.2fkm via %s",
                            result["distance_km"], result["gpx_sources"])
                return result

    # --- essai 2: couverture partielle (1 portail + extension vers la dest) ---
    best_partial = None
    best_usefulness = 0  # ratio distance GPX / distance start-end

    route_dist_m = 1000 * haversine_km(
        start_wgs84[0], start_wgs84[1], end_wgs84[0], end_wgs84[1])

    for portal in corridor:
        pid = portal["node_id"]
        component = nx.node_connected_component(undirected, pid)
        if len(component) < 2:
            continue

        # trouver le noeud le plus proche de la destination dans cette composante
        far_nid, far_dist = _closest_gpx_node_to(end_wgs84, component, coords)
        if far_nid is None or far_nid == pid:
            continue

        # le noeud le plus eloigne doit etre plus proche de la dest que le portail
        portal_to_end = 1000 * haversine_km(
            portal["gpx_coords"][0], portal["gpx_coords"][1],
            end_wgs84[0], end_wgs84[1])
        if far_dist >= portal_to_end:
            continue  # le GPX ne rapproche pas de la destination

        path = nx.shortest_path(G, pid, far_nid, weight="weight")
        gpx_dist = sum(
            1000 * haversine_km(coords[path[i]][0], coords[path[i]][1],
                         coords[path[i+1]][0], coords[path[i+1]][1])
            for i in range(len(path) - 1)
        )
        # "utilite" = combien le GPX avance vers la destination vs la distance totale
        advance_m = portal_to_end - far_dist
        usefulness = advance_m / max(route_dist_m, 1)

        # seuil: le GPX doit couvrir au moins 5% du trajet et > 200m
        if usefulness > best_usefulness and gpx_dist > 200 and usefulness > 0.05:
            best_usefulness = usefulness
            best_partial = {
                "portal": portal,
                "far_nid": far_nid,
                "path": path,
                "gpx_dist": gpx_dist,
                "usefulness": usefulness,
                "remaining_m": far_dist,
            }

    # --- essai 3: reverse partial (portail pres de la dest, GPX vers le depart) ---
    best_reverse = None
    best_rev_usefulness = 0

    for portal in corridor:
        pid = portal["node_id"]
        component = nx.node_connected_component(undirected, pid)
        if len(component) < 2:
            continue

        # noeud le plus proche du depart dans cette composante
        near_nid, near_dist = _closest_gpx_node_to(start_wgs84, component, coords)
        if near_nid is None or near_nid == pid:
            continue

        portal_to_start = 1000 * haversine_km(
            portal["gpx_coords"][0], portal["gpx_coords"][1],
            start_wgs84[0], start_wgs84[1])
        if near_dist >= portal_to_start:
            continue  # le GPX ne rapproche pas du depart

        path = nx.shortest_path(G, near_nid, pid, weight="weight")
        gpx_dist = sum(
            1000 * haversine_km(coords[path[i]][0], coords[path[i]][1],
                         coords[path[i+1]][0], coords[path[i+1]][1])
            for i in range(len(path) - 1)
        )
        advance_m = portal_to_start - near_dist
        usefulness = advance_m / max(route_dist_m, 1)

        if usefulness > best_rev_usefulness and gpx_dist > 200 and usefulness > 0.05:
            best_rev_usefulness = usefulness
            best_reverse = {
                "portal": portal,
                "near_nid": near_nid,
                "path": path,
                "gpx_dist": gpx_dist,
                "usefulness": usefulness,
                "remaining_m": near_dist,
            }

    # choisir le meilleur entre forward et reverse
    if best_partial is not None and (best_reverse is None
                                     or best_usefulness >= best_rev_usefulness):
        # forward partial (portail cote depart)
        p = best_partial
        result = _build_gpx_result(
            net, p["path"], p["portal"], None, "partial")
        far_coords = coords[p["far_nid"]]
        result["gpx_exit_wgs84"] = (far_coords[0], far_coords[1])
        result["remaining_m"] = round(p["remaining_m"])
        result["direction"] = "forward"
        logger.info("route_via_gpx: PARTIAL forward, %.2fkm GPX, "
                    "%.0fm restant, utilite=%.0f%%, via %s",
                    result["distance_km"], p["remaining_m"],
                    p["usefulness"] * 100, result["gpx_sources"])
        return result

    if best_reverse is not None:
        # reverse partial (portail cote destination)
        p = best_reverse
        result = _build_gpx_result(
            net, p["path"], None, p["portal"], "partial")
        entry_coords = coords[p["near_nid"]]
        result["gpx_entry_wgs84"] = (entry_coords[0], entry_coords[1])
        result["remaining_m"] = round(p["remaining_m"])
        result["direction"] = "reverse"
        logger.info("route_via_gpx: PARTIAL reverse, %.2fkm GPX, "
                    "%.0fm restant, utilite=%.0f%%, via %s",
                    result["distance_km"], p["remaining_m"],
                    p["usefulness"] * 100, result["gpx_sources"])
        return result

    logger.info("route_via_gpx: aucun trajet GPX utile trouve")
    return None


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
