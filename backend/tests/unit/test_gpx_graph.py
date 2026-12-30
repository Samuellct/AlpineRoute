# tests graphe GPX overlay

import os
import math
import pytest
from unittest.mock import patch

import gpxpy
import gpxpy.gpx


# ---- helpers pour creer des fichiers GPX de test ----

def _make_gpx_file(path, points):
    """Cree un fichier GPX avec une trace."""
    gpx = gpxpy.gpx.GPX()
    track = gpxpy.gpx.GPXTrack()
    gpx.tracks.append(track)
    seg = gpxpy.gpx.GPXTrackSegment()
    track.segments.append(seg)
    for lat, lon, alt in points:
        seg.points.append(gpxpy.gpx.GPXTrackPoint(lat, lon, elevation=alt))
    with open(path, "w", encoding="utf-8") as f:
        f.write(gpx.to_xml())


@pytest.fixture
def mini_gpx_dir(tmp_path):
    """2 traces GPX synthetiques qui se croisent au milieu."""
    # trace A : N-S, 5 points, ~200m total (secteur Chamonix lat~45.93 lon~6.87)
    trace_a = [
        (45.9310, 6.8700, 3000),
        (45.9305, 6.8700, 2980),
        (45.9300, 6.8700, 2960),  # milieu
        (45.9295, 6.8700, 2940),
        (45.9290, 6.8700, 2920),
    ]
    # trace B : E-W, 5 points, croise A au milieu
    trace_b = [
        (45.9300, 6.8690, 2950),
        (45.9300, 6.8695, 2955),
        (45.9300, 6.8700, 2960),  # ~ meme point que A[2]
        (45.9300, 6.8705, 2955),
        (45.9300, 6.8710, 2950),
    ]

    _make_gpx_file(str(tmp_path / "trace_a.gpx"), trace_a)
    _make_gpx_file(str(tmp_path / "trace_b.gpx"), trace_b)

    entries = [
        {"type": "segment", "gpx_file": "trace_a.gpx",
         "trail_cost": 0.25, "segment_type": "glacier"},
        {"type": "route", "gpx_file": "trace_b.gpx",
         "massif": "Mont-Blanc", "summit": "Test"},
    ]
    return tmp_path, entries


# ---- tests build_graph ----

class TestBuildGraph:
    def test_basic_graph(self, mini_gpx_dir):
        from alpineroute.routing.gpx_graph import build_gpx_graph
        gpx_dir, entries = mini_gpx_dir
        G, nc = build_gpx_graph(entries, gpx_dir=str(gpx_dir))

        assert G.number_of_nodes() > 0
        assert G.number_of_edges() > 0
        for u, v, data in G.edges(data=True):
            assert "weight" in data
            assert "trail_cost" in data
            assert "gpx_source" in data
            assert data["weight"] > 0

    def test_trail_cost_in_range(self, mini_gpx_dir):
        from alpineroute.routing.gpx_graph import build_gpx_graph
        gpx_dir, entries = mini_gpx_dir
        entries[0]["trail_cost"] = 0.7
        G, _ = build_gpx_graph(entries, gpx_dir=str(gpx_dir))
        assert {d["trail_cost"] for *_, d in G.edges(data=True) if d["entry_type"] == "route"} == {0.5}
        assert {d["trail_cost"] for *_, d in G.edges(data=True) if d["entry_type"] == "segment"} == {0.7}

    def test_crossing_traces_share_a_node_of_degree_4(self, mini_gpx_dir):
        import networkx as nx
        from alpineroute.routing.gpx_graph import build_gpx_graph, neighbors_count
        gpx_dir, entries = mini_gpx_dir
        G, nc = build_gpx_graph(entries, gpx_dir=str(gpx_dir))
        cross = [n for n in G if neighbors_count(G, n) == 4]
        assert len(cross) == 1
        assert nc[cross[0]][:2] == pytest.approx((45.93, 6.87), abs=2e-5)
        assert nx.number_weakly_connected_components(G) == 1

    def test_uphill_takes_longer(self, mini_gpx_dir):
        from alpineroute.routing.gpx_graph import build_gpx_graph
        gpx_dir, entries = mini_gpx_dir
        G, nc = build_gpx_graph(entries[:1], gpx_dir=str(gpx_dir))      # 80 m de chute en 220 m
        up = sum(d["weight"] for u, v, d in G.edges(data=True) if nc[v][2] > nc[u][2])
        down = sum(d["weight"] for u, v, d in G.edges(data=True) if nc[v][2] < nc[u][2])
        assert up > down * 1.1

    def test_endpoint_near_another_trace_joins_it(self, tmp_path):
        """Une trace qui finit a 8 m du milieu d'une autre y est raccordee."""
        import networkx as nx
        from alpineroute.routing.gpx_graph import build_gpx_graph, neighbors_count
        _make_gpx_file(str(tmp_path / "t1.gpx"), [(45.93, 6.87, 3000), (45.934, 6.87, 3000)])
        _make_gpx_file(str(tmp_path / "t2.gpx"), [(45.932, 6.8701, 3000), (45.932, 6.875, 3000)])
        entries = [{"type": "route", "gpx_file": f"t{i}.gpx"} for i in (1, 2)]
        G, _ = build_gpx_graph(entries, gpx_dir=str(tmp_path))
        assert nx.number_weakly_connected_components(G) == 1
        assert max(neighbors_count(G, n) for n in G) == 3

    def test_faster_of_two_overlapping_traces_wins(self, tmp_path):
        from alpineroute.routing.gpx_graph import build_gpx_graph
        pts = [(45.93, 6.87, 3000), (45.934, 6.87, 3000)]
        for n in ("slow", "fast"):
            _make_gpx_file(str(tmp_path / f"{n}.gpx"), pts)
        entries = [{"type": "segment", "gpx_file": f"{n}.gpx", "trail_cost": c} for n, c in (("fast", 0.5), ("slow", 0.9))]
        G, _ = build_gpx_graph(entries, gpx_dir=str(tmp_path))
        assert {d["gpx_source"] for *_, d in G.edges(data=True)} == {"fast.gpx"}

    def test_bends_kept_within_a_metre(self, tmp_path):
        import shapely
        from alpineroute.routing.gpx_graph import build_gpx_graph
        from alpineroute.utils import wgs84_to_l93
        # lacets serres, un point tous les 3 m environ
        pts = [(45.93 + i * 2e-5, 6.87 + 1e-4 * math.sin(i / 3), 3000 + i) for i in range(200)]
        _make_gpx_file(str(tmp_path / "t.gpx"), pts)
        G, nc = build_gpx_graph([{"type": "route", "gpx_file": "t.gpx"}], gpx_dir=str(tmp_path))
        lines = [shapely.LineString([wgs84_to_l93(nc[n][1], nc[n][0]) for n in e]) for e in G.edges]
        far = [shapely.union_all(lines).distance(shapely.Point(wgs84_to_l93(lo, la))) for la, lo, _ in pts]
        assert max(far) < 1.8       # 1 m de simplification, noeuds arrondis au metre
        assert len(nc) < 150


# ---- tests portals ----

class TestPortals:
    def test_detect_portals_snap_ok(self, mini_gpx_dir):
        from alpineroute.routing.gpx_graph import build_gpx_graph, _detect_portals

        gpx_dir, entries = mini_gpx_dir
        G, nc = build_gpx_graph(entries, gpx_dir=str(gpx_dir))

        def fake_locate(pt):
            return [{"edges": [{"correlated_lat": pt[0] + 0.0003,
                                "correlated_lon": pt[1]}]}]

        with patch("alpineroute.routing.network.valhalla_locate", side_effect=fake_locate), \
             patch("alpineroute.routing.network.parse_locate_snap") as mock_parse:
            mock_parse.side_effect = lambda loc: (
                loc[0]["edges"][0]["correlated_lat"],
                loc[0]["edges"][0]["correlated_lon"],
            ) if loc else None

            portals, complete = _detect_portals(G, nc)
        assert complete

        assert len(portals) > 0
        for p in portals:
            assert "node_id" in p
            assert "osm_coords" in p
            assert p["snap_m"] <= 200  # GPX_PORTAL_SNAP_M = 200

    def test_detect_portals_too_far(self, mini_gpx_dir):
        from alpineroute.routing.gpx_graph import build_gpx_graph, _detect_portals

        gpx_dir, entries = mini_gpx_dir
        G, nc = build_gpx_graph(entries, gpx_dir=str(gpx_dir))

        # snap a ~500m -> trop loin meme avec GPX_PORTAL_SNAP_M=200
        def fake_locate(pt):
            return [{"edges": [{"correlated_lat": pt[0] + 0.005,
                                "correlated_lon": pt[1]}]}]

        with patch("alpineroute.routing.network.valhalla_locate", side_effect=fake_locate), \
             patch("alpineroute.routing.network.parse_locate_snap") as mock_parse:
            mock_parse.side_effect = lambda loc: (
                loc[0]["edges"][0]["correlated_lat"],
                loc[0]["edges"][0]["correlated_lon"],
            ) if loc else None

            portals, complete = _detect_portals(G, nc)
        assert complete

        assert len(portals) == 0


# ---- tests corridor search ----

class TestCorridorSearch:
    def test_portal_in_corridor(self):
        from alpineroute.routing.gpx_graph import _portals_in_corridor

        # portail a mi-chemin entre start et end
        portals = [{
            "node_id": 0, "gpx_coords": (45.925, 6.88),
            "osm_coords": (45.925, 6.88), "snap_m": 10,
        }]

        result = _portals_in_corridor(portals, (45.92, 6.87), (45.93, 6.89))
        assert len(result) == 1

    def test_portal_outside_corridor(self):
        from alpineroute.routing.gpx_graph import _portals_in_corridor

        # portail tres loin de la ligne start-end
        portals = [{
            "node_id": 0, "gpx_coords": (46.0, 7.0),
            "osm_coords": (46.0, 7.0), "snap_m": 10,
        }]

        result = _portals_in_corridor(portals, (45.92, 6.87), (45.93, 6.89))
        assert len(result) == 0


# ---- tests route_via_gpx ----

class TestRouteViaGpx:
    def _setup_graph_with_portals(self, mini_gpx_dir):
        """Helper: construit le graphe et injecte les portails."""
        import alpineroute.routing.gpx_graph as mod
        gpx_dir, entries = mini_gpx_dir
        G, nc = mod.build_gpx_graph(entries, gpx_dir=str(gpx_dir))

        endpoints = [n for n in G.nodes() if mod.neighbors_count(G, n) == 1]
        portals = []
        for nid in endpoints:
            lat, lon, alt = nc[nid]
            portals.append({
                "node_id": nid,
                "gpx_coords": (lat, lon),
                "osm_coords": (lat + 0.0001, lon),
                "snap_m": 11.0,
            })

        mod.set_network(mod.GpxNetwork(G, nc, tuple(portals)))
        return G, nc, portals

    def test_route_full_coverage(self, mini_gpx_dir):
        import alpineroute.routing.gpx_graph as mod
        G, nc, portals = self._setup_graph_with_portals(mini_gpx_dir)

        north = max(portals, key=lambda p: p["gpx_coords"][0])
        south = min(portals, key=lambda p: p["gpx_coords"][0])

        # start pres du portal nord, end pres du portal sud -> full coverage
        result = mod.route_via_gpx(
            (north["gpx_coords"][0] + 0.0001, north["gpx_coords"][1]),
            (south["gpx_coords"][0] - 0.0001, south["gpx_coords"][1]),
        )[0]

        assert result["coverage"] == "full"
        assert result["distance_km"] > 0
        assert len(result["gpx_coords"]) >= 2
        assert len(result["gpx_sources"]) > 0

    def test_route_partial_coverage(self, mini_gpx_dir):
        """Un seul portail dans le corridor -> partial coverage."""
        import alpineroute.routing.gpx_graph as mod
        gpx_dir, entries = mini_gpx_dir
        G, nc = mod.build_gpx_graph(entries, gpx_dir=str(gpx_dir))

        # un seul portail (le nord de trace A)
        north_nid = max(nc.keys(), key=lambda n: nc[n][0])
        portals = [{
            "node_id": north_nid,
            "gpx_coords": nc[north_nid][:2],
            "osm_coords": (nc[north_nid][0] + 0.0001, nc[north_nid][1]),
            "snap_m": 11.0,
        }]
        mod.set_network(mod.GpxNetwork(G, nc, tuple(portals)))

        # arrivee 2 km au sud de la trace, rien pour la rejoindre : la trace fait un morceau
        south = min(nc.values())
        result = mod.route_via_gpx((nc[north_nid][0] + 0.0001, nc[north_nid][1]), (south[0] - 0.02, south[1]))[0]
        assert result["coverage"] == "partial" and result["direction"] == "forward"
        assert result["gpx_exit_wgs84"] == pytest.approx(south[:2], abs=1e-4) and result["remaining_m"] > 2000

    def test_route_too_far(self, mini_gpx_dir):
        import alpineroute.routing.gpx_graph as mod
        self._setup_graph_with_portals(mini_gpx_dir)

        # start et end tres loin du graphe -> corridor ne trouvera rien
        result = mod.route_via_gpx((46.5, 7.5), (46.6, 7.6))
        assert result == []

    def test_no_portals_no_result(self):
        """Aucun portail detecte -> None."""
        import alpineroute.routing.gpx_graph as mod

        mod.set_network(None)

        result = mod.route_via_gpx((45.93, 6.87), (45.94, 6.88))
        assert result == [] and not mod.near_a_trace((45.93, 6.87), (45.94, 6.88))


class TestWaysIn:
    """Trace droite de 1,1 km vers le nord, portails aux deux bouts seulement."""

    @pytest.fixture
    def straight(self, tmp_path):
        import alpineroute.routing.gpx_graph as mod
        _make_gpx_file(str(tmp_path / "t.gpx"), [(44.0 + i * 1e-4, 6.0, 1000 + 4 * i) for i in range(101)])
        G, nc = mod.build_gpx_graph([{"type": "route", "gpx_file": "t.gpx"}], gpx_dir=str(tmp_path))
        ends = sorted(nc, key=lambda n: nc[n][0])
        portals = tuple({"node_id": n, "gpx_coords": nc[n][:2], "osm_coords": nc[n][:2], "snap_m": 0.0} for n in (ends[0], ends[-1]))
        mod.set_network(mod.GpxNetwork(G, nc, portals))
        return mod

    def test_start_on_the_trace_does_not_go_back_to_its_end(self, straight):
        r = straight.route_via_gpx((44.004, 6.0), (44.01, 6.0))[0]
        assert r["coverage"] == "full"
        assert 1000 * r["distance_km"] == pytest.approx(667, abs=12)
        assert r["entry_portal"]["gpx_coords"][0] == pytest.approx(44.004, abs=1e-5)
        assert straight.current_network().graph.number_of_edges() == 2      # le reseau publie n'a pas bouge

    def test_pair_chosen_by_time_not_by_distance(self, straight):
        # l'accroche du nord est plus pres a vol d'oiseau, mais trois heures de marche
        times = {44.0: 600.0, 44.01: 10800.0}
        r = straight.route_via_gpx((44.006, 6.004), (44.0101, 6.0), ride_in=lambda to: ([times[round(p[0], 2)] for p in to], [1, 1]),
                                   ride_out=lambda to: ([20000.0, 10.0], [1, 0.01]))
        assert r[0]["entry_portal"]["gpx_coords"][0] == pytest.approx(44.0, abs=1e-5)
        assert len(r) == 1

    def test_calls_to_the_engine_are_bounded(self, straight):
        asked = []

        def ride(to):
            asked.append(len(to))
            return [60.0] * len(to), [0.1] * len(to)
        found = straight.route_via_gpx((44.0, 6.002), (44.01, 6.002), ride_in=ride, ride_out=ride)
        assert len(asked) == 2 and 1 <= len(found) <= straight.GPX_TRIES


    def test_trace_far_too_long_is_not_even_tried(self, straight):
        a, b = (44.0, 6.002), (44.01, 6.002)
        assert straight.route_via_gpx(a, b, best_s=1800) and straight.route_via_gpx(a, b, best_s=300) == []
        far = lambda to: ([60.0] * len(to), [9.0] * len(to))     # 9 km par le reseau : 1 h 30 au moins
        assert straight.route_via_gpx(a, b, ride_in=far, ride_out=far, best_s=1800) == []
        # a 2 km de la trace des deux cotes : elle ne fait plus la moitie du trajet
        side = lambda to: ([1500.0] * len(to), [2.0] * len(to))
        c, d = (44.0, 6.02), (44.01, 6.02)
        assert straight.route_via_gpx(c, d, ride_in=side, ride_out=side, best_s=9000)
        assert straight.route_via_gpx(c, d, ride_in=side, ride_out=side, best_s=2000) == []


def test_crossed_trails_are_ways_in(tmp_path, monkeypatch):
    import geopandas as gpd
    import alpineroute.routing.gpx_graph as mod
    from shapely.geometry import LineString
    from alpineroute.utils import wgs84_to_l93
    _make_gpx_file(str(tmp_path / "t.gpx"), [(44.0 + i * 1e-4, 6.0, 1000) for i in range(101)])

    def across(lat):
        x, y = wgs84_to_l93(6.0, lat)
        return LineString([(x - 50, y), (x + 50, y)])
    trails = gpd.GeoDataFrame({"trail_class": ["trail_t2"] * 3}, geometry=[across(44.003), across(44.0033), across(44.007)])
    monkeypatch.setattr(mod, "nearby_trails", lambda xy: trails)
    G, nc = mod.build_gpx_graph([{"type": "route", "gpx_file": "t.gpx"}], gpx_dir=str(tmp_path))
    # deux sentiers a 33 m l'un de l'autre : une seule entree
    assert sorted(round(nc[n][0], 3) for n in G.graph["crossings"]) == [44.003, 44.007]
    with patch("alpineroute.routing.network.valhalla_locate", return_value=[{}]) as locate, \
         patch("alpineroute.routing.network.parse_locate_snap", return_value=None):
        portals, _ = mod._detect_portals(G, nc)
    assert len(portals) == 2 and locate.call_count == 2     # les deux bouts seulement, rien pour les croisements



# ---- test rebuild ----

class TestRebuild:
    def test_rebuild_updates_cache(self, mini_gpx_dir):
        import alpineroute.routing.gpx_graph as mod
        gpx_dir, entries = mini_gpx_dir

        original_load = mod.load_gpx

        def patched_load(path, drawn=True):
            fname = os.path.basename(path)
            return original_load(os.path.join(str(gpx_dir), fname))

        with patch.object(mod, "load_gpx", side_effect=patched_load):
            info = mod.rebuild_gpx_graph(entries)

        assert info["n_nodes"] > 0
        assert info["n_edges"] > 0
        net = mod.current_network()
        assert net is not None and net.graph.number_of_nodes() == info["n_nodes"]
        assert net.portals is None   # detection lazy, au premier calcul


# ---- test point to segment distance ----

class TestPointToSegment:
    def test_perpendicular(self):
        from alpineroute.routing.gpx_graph import _point_to_segment_dist_m
        # point au milieu perpendiculaire
        dist, t = _point_to_segment_dist_m(
            45.925, 6.88,    # point
            45.92, 6.87,     # segment start
            45.93, 6.87,     # segment end
        )
        assert dist > 500   # ~800m a l'est
        assert 0.4 < t < 0.6  # milieu du segment

    def test_on_segment(self):
        from alpineroute.routing.gpx_graph import _point_to_segment_dist_m
        # point sur le segment
        dist, t = _point_to_segment_dist_m(
            45.925, 6.87,
            45.92, 6.87,
            45.93, 6.87,
        )
        assert dist < 10  # quasi sur la ligne


# ---- exp. F de l'audit : rechargement pendant la detection des portails ----

@pytest.fixture(autouse=True)
def _reset_network():
    yield
    import alpineroute.routing.gpx_graph as mod
    mod.set_network(None)


def _trace(path, lat0, lon0, n=60):
    _make_gpx_file(path, [(lat0 + i * 0.0003, lon0 + i * 0.0003, 2000 + i) for i in range(n)])


class TestReloadRace:
    def _two_zones(self, tmp_path):
        _trace(tmp_path / "a.gpx", 45.90, 6.85)   # zone 1
        _trace(tmp_path / "b.gpx", 46.30, 7.20)   # zone 2, tres loin
        return [{"type": "route", "gpx_file": "a.gpx"}], [{"type": "route", "gpx_file": "b.gpx"}]

    def test_reload_pendant_portails_rien_de_perime(self, tmp_path):
        import alpineroute.routing.gpx_graph as mod
        e1, e2 = self._two_zones(tmp_path)
        net1 = mod.GpxNetwork(*mod.build_gpx_graph(e1, gpx_dir=str(tmp_path)))
        net2 = mod.GpxNetwork(*mod.build_gpx_graph(e2, gpx_dir=str(tmp_path)))
        mod.set_network(net1)
        calls = {"n": 0}

        def locate(pt, **k):
            calls["n"] += 1
            if calls["n"] == 1:      # POST /admin/reload-index pendant la detection
                mod.rebuild_gpx_graph(network=net2)
            return [{"edges": [{"correlated_lat": pt[0], "correlated_lon": pt[1]}]}]

        with patch("alpineroute.routing.network.valhalla_available", return_value=True), \
             patch("alpineroute.routing.network.valhalla_locate", side_effect=locate):
            ready = mod._ensure_portals(net1)

        # les portails calcules sont ceux de net1, coherents avec net1
        assert ready.graph is net1.graph and len(ready.portals) >= 2
        for p in ready.portals:
            assert ready.node_coords[p["node_id"]][:2] == pytest.approx(p["gpx_coords"])
        # le reseau courant est net2, sans portails perimes de net1
        cur = mod.current_network()
        assert cur is net2 and cur.portals is None

    def test_engine_lost_on_the_way_is_asked_again(self, tmp_path):
        import alpineroute.routing.gpx_graph as mod
        e1, _ = self._two_zones(tmp_path)
        net = mod.GpxNetwork(*mod.build_gpx_graph(e1, gpx_dir=str(tmp_path)))
        mod.set_network(net)
        found = [{"edges": [{"correlated_lat": 45.93, "correlated_lon": 6.87}]}]
        with patch("alpineroute.routing.network.valhalla_available", return_value=True), \
             patch("alpineroute.routing.network.valhalla_locate", return_value=None) as locate:
            assert mod._ensure_portals(net).portals == ()
            assert mod.current_network().portals is None        # rien de publie
            locate.return_value = found
            mod._ensure_portals(mod.current_network())
            assert mod.current_network().portals is not None

    def test_lecture_concurrente_sans_keyerror(self, tmp_path):
        # 3 threads : calculs pendant des rechargements, aucun KeyError ni noeud orphelin
        import threading
        import alpineroute.routing.gpx_graph as mod
        e1, e2 = self._two_zones(tmp_path)
        nets = [mod.GpxNetwork(*mod.build_gpx_graph(e, gpx_dir=str(tmp_path))) for e in (e1, e2)]
        for n in nets:
            ends = [k for k in n.graph if n.graph.degree(k) == 1]
            object.__setattr__(n, "portals", tuple(
                {"node_id": k, "gpx_coords": n.node_coords[k][:2],
                 "osm_coords": n.node_coords[k][:2], "snap_m": 1.0} for k in ends))
        mod.set_network(nets[0])
        errors, stop = [], threading.Event()

        def reload_loop():
            i = 0
            while not stop.is_set():
                mod.set_network(nets[i % 2])
                i += 1

        def route_loop():
            try:
                for _ in range(200):
                    mod.route_via_gpx((45.9001, 6.8501), (45.9177, 6.8677))
            except Exception as e:  # noqa
                errors.append(e)

        t_reload = threading.Thread(target=reload_loop)
        routers = [threading.Thread(target=route_loop) for _ in range(2)]
        t_reload.start()
        for r in routers:
            r.start()
        for r in routers:
            r.join(30)
        stop.set()
        t_reload.join(5)
        assert errors == []
