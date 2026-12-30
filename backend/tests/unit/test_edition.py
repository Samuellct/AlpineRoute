# edition de donnees : lecture du manifeste, emprise, couches OSM sans reseau
import json
import os

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from alpineroute.cost import barriers, trails
from alpineroute.dem import edition
from alpineroute.routing import profile
from alpineroute.utils import DataNotFoundError

BBOX = {"xmin": 1001000, "ymin": 6541000, "xmax": 1002000, "ymax": 6542000}
TRAIL_TAGS = ["highway", "surface", "tracktype", "sac_scale", "foot", "access"]
BARRIER_TAGS = ["waterway", "highway", "bridge", "ford", "natural"]


def _fgb(path, tags, rows):
    gdf = gpd.GeoDataFrame([{**{t: r.get(t, "") for t in tags}, "geometry": LineString(r["xy"])} for r in rows],
                           crs="EPSG:2154")
    gdf.to_file(path, driver="FlatGeobuf")


@pytest.fixture
def osm_edition(edition_dir):
    osm = edition_dir / "v1" / "osm"
    osm.mkdir(parents=True)
    on = [(1001002, 6541990), (1001018, 6541990)]
    far = [(1050000, 6500000), (1050010, 6500000)]
    _fgb(osm / "trails.fgb", TRAIL_TAGS, [{"highway": "path", "sac_scale": "mountain_hiking", "xy": on},
                                          {"highway": "via_ferrata", "xy": on}, {"highway": "path", "xy": far}])
    _fgb(osm / "barriers.fgb", BARRIER_TAGS, [{"natural": "cliff", "xy": on}, {"waterway": "river", "xy": far}])
    (osm / "via_ferrata_ids.json").write_text(json.dumps({"way_ids": [7, 9]}))
    (edition_dir / "v1" / "manifest.json").write_text(
        json.dumps({"osm": {"bbox_wgs84": [6.0, 45.0, 7.5, 46.5]}}))
    (edition_dir / "current.txt").write_text("v1\n")
    return edition_dir


def test_no_edition():
    assert edition.component("osm") is None and edition.signature() == ""
    with pytest.raises(DataNotFoundError):
        trails.load_trails(BBOX)
    assert trails.get_trail_gdf(BBOX) is None


def test_layers_read_by_bbox(osm_edition, fake_transform):
    assert len(trails.load_trails(BBOX)) == 2
    assert len(barriers.load_barriers(BBOX)) == 1
    # via ferrata presente dans la donnee, jamais comptee comme sentier
    assert list(trails.get_trail_gdf(BBOX)["trail_class"]) == ["trail_t1t2"]
    r = trails.get_trail_cost(BBOX, fake_transform, (20, 20))
    assert r[10, 10] < 1.0 <= r[0, 0]
    assert np.any(barriers.get_barrier_masks(BBOX, fake_transform, (20, 20))["cliff_mask"])


def test_outside_extent_raises(osm_edition):
    far = {"xmin": 700000, "ymin": 6600000, "xmax": 701000, "ymax": 6601000}
    with pytest.raises(DataNotFoundError):
        barriers.load_barriers(far)


def test_via_ferrata_from_edition(osm_edition):
    assert profile.via_ferrata_way_ids() == {7, 9}


def test_signature_follows_manifest(osm_edition):
    s1 = edition.signature()
    (osm_edition / "v2").mkdir()
    (osm_edition / "v2" / "manifest.json").write_text("{}")
    (osm_edition / "current.txt").write_text("v2")
    assert edition.signature() not in ("", s1)


def test_cliff_open_under_trail(osm_edition, fake_transform):
    from unittest.mock import patch
    from alpineroute.stages import context, terrain as terrain_stage
    from tests._synth import fake_req
    ctx = context.Ctx(req=fake_req(), start=None, end=None, profile=None, max_diff=None,
                       progress=context.ProgressReporter())
    _, masks, *_ = terrain_stage._osm_layers(ctx, BBOX, fake_transform, (20, 20))
    assert ctx.degraded == [] and not masks["barrier_mask"][10, 10]
    # pareil pour une riviere passee par un sentier sans pont dans osm
    river = np.ones((20, 20), bool)
    empty = np.zeros((20, 20), bool)
    with patch("alpineroute.stages.terrain.get_barrier_masks", return_value={
            "barrier_mask": river, "stream_mask": empty, "cliff_mask": empty}):
        _, masks, *_ = terrain_stage._osm_layers(ctx, BBOX, fake_transform, (20, 20))
    assert not masks["barrier_mask"][10, 10] and masks["barrier_mask"][0, 0]
    with patch("alpineroute.stages.terrain.get_trail_cost", return_value=np.ones((20, 20), np.float32)):
        _, masks, *_ = terrain_stage._osm_layers(ctx, BBOX, fake_transform, (20, 20))
    assert masks["barrier_mask"][10, 10]


# ---- MNT de l'edition ----

@pytest.fixture
def mnt_edition(edition_dir):
    """2 x 1 dalles en pente reguliere vers l'est (1001 et 1002), 1003 sans lidar."""
    import rasterio
    from rasterio.transform import from_origin
    d = edition_dir / "v1" / "mnt"
    d.mkdir(parents=True)
    keys = ["1001-6542", "1002-6542"]
    for n, k in enumerate(keys):
        z = np.broadcast_to(2000 + 0.5 * (np.arange(1000) + 1000 * n), (1000, 1000)).astype(np.float32)
        slope = np.full((1000, 1000), 26.5, np.float32)
        layers = {"dem": z, "slope": edition.encode_slope(slope),
                  "aspect": edition.encode_aspect(np.full_like(slope, 270), slope)}
        for name, a in layers.items():
            with rasterio.open(d / f"{k}_{name}.tif", "w", driver="GTiff", width=1000, height=1000, count=1,
                               dtype=a.dtype, crs="EPSG:2154",
                               transform=from_origin(int(k[:4]) * 1000, 6542000, 1, 1)) as ds:
                ds.write(a, 1)
    (edition_dir / "v1" / "manifest.json").write_text(json.dumps(
        {"mnt": {"bbox_l93": [1001000, 6541000, 1004000, 6542000], "tiles": dict.fromkeys(keys, "2025-06-13Z")}}))
    (edition_dir / "current.txt").write_text("v1")
    return edition_dir


def _b(x0, y0, x1, y1):
    return {"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1}


def test_terrain_across_tiles(mnt_edition):
    r = edition.read_terrain(_b(1001900, 6541200, 1002100, 6541300), 1.0)
    assert r["dem"].shape == (100, 200)
    assert np.allclose(r["dem"][0], 2000 + 0.5 * np.arange(900, 1100))
    assert (r["transform"].c, r["transform"].f) == (1001900, 6541300)
    assert np.all(r["slope"] == 26.5) and np.all(r["aspect"] == 270)


def test_line_across_tiles(mnt_edition):
    # une ligne qui passe la couture puis sort du lidar
    x = np.arange(1001990.5, 1003010, 10.0)
    r = edition.sample_line(np.c_[x, np.full(len(x), 6541500.3)])
    inside = x < 1003000
    assert np.allclose(r["dem"][inside], 2000 + 0.5 * np.floor(x[inside] - 1001000))
    assert np.isnan(r["dem"][~inside]).all() and np.isnan(r["slope"][~inside]).all()
    assert np.all(r["slope"][inside] == 26.5) and np.all(r["aspect"][inside] == 270)
    # comme la grille du calcul, au meme endroit
    g = edition.read_terrain(_b(1001900, 6541400, 1002100, 6541600), 1.0)
    assert r["dem"][1] == g["dem"][99, 100]
    assert edition.sample_line(np.array([[1003500.0, 6541500.0]])) is None


def test_terrain_coarser_is_mean(mnt_edition):
    r = edition.read_terrain(_b(1001000, 6541000, 1002000, 6542000), 5.0)
    assert r["dem"].shape == (200, 200) and r["slope"] is None
    assert r["dem"][0, 0] == pytest.approx(2001.0)
    assert np.abs(r["roughness"][2:-2, 2:-2]).max() < 1e-3     # plan lisse


def test_roughness_same_at_every_mesh(mnt_edition):
    # calculee a 1 m puis moyennee, et sans couture entre les bandes d'1 km
    import rasterio
    rng = np.random.default_rng(3)
    with rasterio.open(mnt_edition / "v1" / "mnt" / "1001-6542_dem.tif", "r+") as ds:
        ds.write(ds.read(1) + rng.normal(0, 0.2, (1000, 1000)).astype(np.float32), 1)
    b = _b(1001000, 6541000, 1002000, 6542000)
    fine = edition.read_terrain(b, 1.0)["roughness"]
    for k in (2, 5):
        got = edition.read_terrain(b, float(k))["roughness"]
        assert np.allclose(got, edition._block_mean(fine, k), atol=1e-5)


def test_terrain_tile_without_lidar_is_nodata(mnt_edition):
    r = edition.read_terrain(_b(1002000, 6541000, 1004000, 6542000), 2.0)
    assert np.all(r["dem"][:, 500:] == -9999) and np.all(r["dem"][:, :500] > 0)


@pytest.mark.parametrize("bbox,res", [
    (_b(1000000, 6541000, 1002000, 6542000), 1.0),   # deborde
    (_b(1001000, 6541000, 1002000, 6542000), 0.5),   # plus fin que l'edition
    (_b(1003000, 6541000, 1004000, 6542000), 1.0),   # que du vide
])
def test_terrain_left_to_ign(mnt_edition, bbox, res):
    assert edition.read_terrain(bbox, res) is None


def test_clamp_bbox(mnt_edition):
    from alpineroute.utils import l93_to_wgs84
    inside = [l93_to_wgs84(x, 6541500)[::-1] for x in (1001500, 1002500)]
    big = {"bbox_l93": _b(997000, 6537000, 1007000, 6546000), "bbox_wgs84": {}}
    assert edition.clamp_bbox(big, *inside, 1.0)["bbox_l93"] == _b(1001000, 6541000, 1004000, 6542000)
    assert edition.clamp_bbox(big, *inside, 0.5) is big
    assert edition.clamp_bbox(big, inside[0], (46.5, 6.0), 1.0) is big


def test_pipeline_no_ign_call(mnt_edition):
    # reseau coupe par conftest, et get_dem interdit : le relief vient de l'edition
    from unittest.mock import patch
    from alpineroute.stages import context, terrain as terrain_stage
    from tests._synth import fake_req
    ctx = context.Ctx(req=fake_req(), start=None, end=None, profile=None, max_diff=None,
                       progress=context.ProgressReporter())
    with patch.object(terrain_stage, "get_dem", side_effect=AssertionError("appel IGN")):
        relief, info = terrain_stage._load_dem(ctx, _b(1001000, 6541000, 1002000, 6542000), {})
    assert relief["slope"] is not None or ctx.req.resolution != 1.0
    assert info["source"] == "lidar_hd"


def test_two_passes_reach_1m(mnt_edition, monkeypatch):
    # sans maille demandee : zone a 5 m, puis couloir a 1 m, sur des emprises qui restent dans l'edition
    from alpineroute import pipeline
    from alpineroute.stages import path as path_stage, terrain as terrain_stage
    from alpineroute.utils import l93_to_wgs84
    from tests._synth import fake_req, pipeline_patches
    (a_lon, a_lat), (b_lon, b_lat) = l93_to_wgs84(1001300, 6541500), l93_to_wgs84(1001900, 6541420)
    seen, real = [], path_stage.raster_pass
    monkeypatch.setattr(path_stage, "raster_pass",
                        lambda ctx, b, res, *k: seen.append((res, b["bbox_l93"])) or real(ctx, b, res, *k))
    monkeypatch.setattr(terrain_stage, "save_cost_cache", lambda *x, **k: None)
    monkeypatch.setattr(terrain_stage, "get_cached_cost", lambda key: None)
    pct = []
    with pipeline_patches(None, compute_bbox=None, wgs84_to_pixel=None,
                          get_dem={"side_effect": AssertionError("appel IGN")}):
        r = pipeline.run_pipeline(fake_req(start_lat=a_lat, start_lon=a_lon, end_lat=b_lat, end_lon=b_lon,
                                           resolution=None, n_alternatives=1), lambda p, step: pct.append(p))
    assert [res for res, _ in seen] == [5.0, 1.0]
    assert r["dem_resolution_m"] == 1.0 and r["n_routes"] == 2
    lon, lat, z = r["route"]["geometry"]["coordinates"][0]
    assert (lon, lat) == pytest.approx((a_lon, a_lat), abs=2e-5)
    assert z == pytest.approx(2150, abs=1)
    assert pct == sorted(pct)       # la barre ne recule pas entre les deux passes


# ---- construction (scripts) ----

def _script(name):
    import importlib
    import os
    import sys
    p = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)
    return importlib.import_module(name)


def test_to_1m_half_pixel():
    # plan incline : les centres IGN tombent sur les metres ronds, ceux de sortie sur les demis
    be = _script("build_edition")
    col = np.arange(be.RAW + 1) * 0.5
    raw = np.broadcast_to(col[:-1], (be.RAW, be.RAW)).astype(np.float32)
    nxt = np.full((be.RAW, be.RAW), col[-1], np.float32)
    out = be.to_1m(raw, nxt, raw, nxt)
    assert np.allclose(out[0], np.arange(1000) + 0.5)
    lone = be.to_1m(raw, None, None, None)      # bord du lidar : pas de trou
    assert np.all(lone != -9999) and np.allclose(lone[0, :-1], np.arange(999) + 0.5)


def test_manifest_verify_and_activate(tmp_path):
    from unittest.mock import patch
    ed = _script("_edition")
    with patch.object(ed, "EDITION_DIR", str(tmp_path)):
        f = tmp_path / "v9" / "osm" / "a.txt"
        f.parent.mkdir(parents=True)
        f.write_text("ok")
        ed.write_component("v9", "osm", {"date_osm": "2026-12-23"}, ["osm/a.txt"])
        assert ed.verify("v9") == []
        ed.activate("v9")
        assert (tmp_path / "current.txt").read_text().strip() == "v9"
        f.write_text("abime")
        assert ed.verify("v9") == ["osm: osm/a.txt"]
        with pytest.raises(SystemExit):
            ed.activate("v9")


def test_check_lists_reedited_tiles(tmp_path, capsys):
    from unittest.mock import patch
    ed, be = _script("_edition"), _script("build_edition")
    feat = lambda k, d: {"properties": {"coordonnees_nw": k, "date_edition": d}}  # noqa: E731
    with patch.object(ed, "EDITION_DIR", str(tmp_path)):
        ed.write_component("v9", "mnt", {"bbox_l93": [0, 0, 1, 1], "tiles": {"a": "2024", "b": "2024"}}, [])
        with patch.object(be.download, "discover_tiles", return_value=[feat("a", "2024"), feat("b", "2026")]):
            assert be.check("v9") == [("b", "2024", "2026")]
    assert "1 dalle(s)" in capsys.readouterr().out


# ---- glaciers ----

def test_glaciers_from_edition_else_rgi(edition_dir, fake_transform):
    from unittest.mock import patch
    from shapely.geometry import box
    from alpineroute.cost import glacier
    d = edition_dir / "v1" / "glaciers"
    d.mkdir(parents=True)
    gpd.GeoDataFrame({"source": ["BD TOPO"]}, geometry=[box(1001000, 6541990, 1001010, 6542000)],
                     crs="EPSG:2154").to_file(d / "glaciers.fgb", driver="FlatGeobuf")
    (edition_dir / "v1" / "manifest.json").write_text(
        json.dumps({"glaciers": {"bbox_wgs84": [4.0, 43.0, 17.5, 49.0]}}))
    with patch.object(glacier, "find_rgi_shapefiles", return_value=[]):
        with pytest.raises(DataNotFoundError):
            glacier.load_glaciers(BBOX)
        (edition_dir / "current.txt").write_text("v1")
        assert glacier.get_glacier_mask(BBOX, fake_transform, (20, 20)).sum() == 100
        assert glacier.get_glacier_mask(_b(1003000, 6541000, 1004000, 6542000), fake_transform, (20, 20)) is None


def test_glacier_merge_cuts_at_border():
    import shapely
    from shapely.geometry import box
    bg = _script("build_glaciers")
    france = box(0, 0, 100, 100)
    bd = gpd.GeoDataFrame({"date_modification": ["2024-06-05T13:08:08Z"]},
                          geometry=[box(50, 0, 150, 10)], crs="EPSG:2154")
    rgi = gpd.GeoDataFrame({"glac_name": [None], "src_date": ["2003-08-13"]},
                           geometry=[shapely.force_3d(box(50, 0, 150, 10))], crs="EPSG:2154")
    g = bg.merge(bd, rgi, france)
    assert dict(zip(g["source"], g.area)) == {"BD TOPO": 500, "RGI 7.0": 500}
    assert set(g["date"]) == {"2024-06-05", "2003-08-13"}


# ---- occupation du sol ----

def test_landcover_compose_priorities():
    from rasterio.transform import from_origin
    from shapely.geometry import box
    from alpineroute.cost import landcover as lc
    bl = _script("build_landcover")
    # 1 ligne de 8 px : eau WC, arbre WC, herbe WC, ... ; france sauf les 2 derniers
    wc = np.array([[80, 10, 30, 60, 60, 30, 10, 80]], np.uint8)
    france = np.array([[1, 1, 1, 1, 1, 1, 0, 0]], bool)
    cell = lambda i, j=None: box(i, 0, (i if j is None else j) + 1, 1)  # noqa: E731
    gdf = lambda rows, *cols: gpd.GeoDataFrame([dict(zip(cols, r[:-1])) for r in rows],  # noqa: E731
                                               geometry=[r[-1] for r in rows], crs="EPSG:2154")
    veg = gdf([("Forêt fermée mixte", cell(2)), ("Lande ligneuse", cell(3)), ("Haie", cell(0))], "nature")
    water = gdf([("Lac", "Permanent", cell(4)), ("Lac", "Intermittent", cell(5)),
                 ("Glacier, névé", "Permanent", cell(0))], "nature", "persistance")
    out = bl.compose(wc, france, veg, water, gdf([("x", cell(5))], "nature"), from_origin(0, 1, 1, 1))
    assert out[0].tolist() == [lc.MINERAL, lc.GRASS, lc.FOREST, lc.SHRUB, lc.LAKE, lc.BUILDING,
                               lc.FOREST, lc.LAKE]


def test_landcover_edition_and_lakes(edition_dir, fake_transform):
    import rasterio
    from rasterio.transform import from_origin
    from unittest.mock import patch
    from alpineroute.stages import context, terrain as terrain_stage
    from alpineroute.cost import landcover as lc
    from tests._synth import fake_req
    d = edition_dir / "v1" / "landcover"
    d.mkdir(parents=True)
    a = np.full((500, 500), lc.BUILDING, np.uint8)
    a[:5, :5] = lc.LAKE         # 10 x 10 m au coin de la grille de test
    with rasterio.open(d / "landcover.tif", "w", driver="GTiff", width=500, height=500, count=1,
                       dtype="uint8", crs="EPSG:2154", transform=from_origin(1001000, 6542000, 2, 2)) as ds:
        ds.write(a, 1)
    (edition_dir / "v1" / "manifest.json").write_text(json.dumps(
        {"landcover": {"bbox_l93": [1001000, 6541000, 1002000, 6542000]}}))
    assert lc.get_lake_mask(BBOX, (20, 20), fake_transform) is None
    (edition_dir / "current.txt").write_text("v1")
    b = _b(1001000, 6541980, 1001020, 6542000)
    assert lc.get_landcover_cost({}, b, (20, 20), fake_transform)[15, 15] == 2.0
    lakes = lc.get_lake_mask(b, (20, 20), fake_transform)
    assert lakes[:10, :10].all() and lakes.sum() == 100

    # lac = mur, sauf sur un sentier
    trail = np.ones((20, 20), np.float32)
    trail[4] = 0.3
    ctx = context.Ctx(req=fake_req(), start=None, end=None, profile=None, max_diff=None,
                       progress=context.ProgressReporter())
    with patch.object(terrain_stage, "get_trail_cost", return_value=trail):
        _, masks, *_ = terrain_stage._osm_layers(ctx, b, fake_transform, (20, 20))
    assert masks["barrier_mask"][2, 2] and not masks["barrier_mask"][4, 2]


def test_multipliers_bounded():
    from alpineroute.config import LANDCOVER_MULTIPLIERS
    assert all(1.0 <= m <= 2.0 for m in LANDCOVER_MULTIPLIERS.values())


# ---- extraction OSM ----

def test_osm_underground_ways_skipped():
    bo = pytest.importorskip("osmium") and _script("build_osm")
    assert bo.underground({"highway": "trunk", "tunnel": "yes"})
    assert bo.underground({"waterway": "stream", "tunnel": "culvert"})
    assert not bo.underground({"highway": "path"})
    assert not bo.underground({"highway": "path", "tunnel": "building_passage"})


# ---- relief a 30 m et espaces proteges ----

def test_blend_has_no_step_and_forgets_far_away():
    b = _script("build_edition")
    far = np.full((700, 700), 1000.0)
    lidar = np.full((700, 700), np.nan)
    lidar[:, :200] = 1040 + 5 * np.sin(np.arange(700) / 30)[:, None]
    z, hole = b.blend(lidar, far)
    assert np.isfinite(z).all() and (hole == np.isnan(lidar)).all()
    assert np.abs(z[:, 200] - z[:, 199]).max() < 1.5          # 40 m d'ecart entre les deux sources
    assert np.array_equal(z[:, :200], lidar[:, :200]) and np.allclose(z[:, 505:], 1000)
    z, hole = b.blend(np.full((50, 50), np.nan), far[:50, :50])
    assert hole.all() and (z == 1000).all()


@pytest.fixture
def coarse_edition(mnt_edition):
    """1002 vient de Copernicus, 1001 a un coin a 30 m."""
    import rasterio
    from rasterio.transform import from_origin
    p = mnt_edition / "v1" / "manifest.json"
    m = json.loads(p.read_text())
    m["mnt"].update(coarse_tiles=["1002-6542"], mixed_tiles=["1001-6542"])
    p.write_text(json.dumps(m))
    a = np.zeros((1000, 1000), np.uint8)
    a[:7, :13] = 1
    with rasterio.open(mnt_edition / "v1" / "mnt" / "1001-6542_coarse.tif", "w", driver="GTiff", width=1000, height=1000,
                       count=1, dtype="uint8", crs="EPSG:2154", transform=from_origin(1001000, 6542000, 1, 1)) as ds:
        ds.write(a, 1)
    return mnt_edition


def test_coarse_cells_follow_the_relief(coarse_edition):
    b = _b(1001000, 6541000, 1003000, 6542000)
    fine = edition.read_terrain(b, 1.0)["coarse"]
    assert fine[:, 1000:].all() and fine[:, :1000].sum() == 7 * 13
    wide = edition.read_terrain(b, 5.0)["coarse"]
    assert wide.shape == (200, 400) and wide[:, 200:].all() and wide[:, :200].sum() == 2 * 3
    got = edition.sample_line(np.array([[1001005.5, 6541995.5], [1001500.5, 6541500.5], [1002500.5, 6541500.5]]))
    assert got["coarse"].tolist() == [True, False, True]


def _across(profile=None, start=1001300, end=1002700, trails=None):
    from alpineroute import pipeline
    from alpineroute.utils import l93_to_wgs84
    from tests._synth import fake_req, pipeline_patches
    (a_lon, a_lat), (b_lon, b_lat) = l93_to_wgs84(start, 6541500), l93_to_wgs84(end, 6541500)
    layers = {} if trails is None else {"get_trail_cost": {"side_effect": trails}}
    with pipeline_patches(None, compute_bbox=None, wgs84_to_pixel=None, **layers,
                          get_dem={"side_effect": AssertionError("appel IGN")}):
        return pipeline.run_pipeline(fake_req(start_lat=a_lat, start_lon=a_lon, end_lat=b_lat, end_lon=b_lon,
                                              resolution=None, profile=profile))


def test_off_trail_on_30m_relief_is_never_first(coarse_edition):
    r = _across(dict(max_grade=4))
    assert r["status"] == "out_of_profile" and r["route"] is None
    p = r["routes"][0]["properties"]
    # 700 m a vol d'oiseau, un peu plus avec les lacets
    assert p["out_of_profile"] == [{"reason": "unverified_slope", "km": p["unverified_km"]}]
    # les deux km sont arrondis a 10 m, et le trace exact change d'un processeur a l'autre
    assert p["unverified_km"] >= 0.7 and p["distance_km"] - p["unverified_km"] >= 0.689
    text = next(w["message"] for w in r["warnings"] if w["code"] == "coarse_relief")
    assert "à la pente non vérifiée" in text
    assert [f["to"] for f in r["decision"]["fallbacks"]][-2:] == ["unverified", "out_of_profile"]


def test_trail_on_30m_relief_stays_first(coarse_edition):
    def trail(bbox, tr, shape, max_grade=None):
        out = np.ones(shape, np.float32)
        r = int((tr.f - 6541500) / -tr.e)
        out[r - 3:r + 4] = 0.85
        return out
    r = _across(dict(max_grade=4), trails=trail)
    assert r["status"] == "ok" and "out_of_profile" not in r["route"]["properties"]
    assert "coarse_relief" in [w["code"] for w in r["warnings"]]


def test_short_bit_on_30m_relief_is_told_not_refused(coarse_edition):
    r = _across(dict(max_grade=4), end=1002050)
    assert r["status"] == "ok"
    assert 0.04 < r["route"]["properties"]["unverified_km"] <= 0.1


@pytest.fixture
def protected_edition(mnt_edition):
    """Bande protegee de 400 m entre les deux dalles : (regle) -> pose la couche."""
    import geopandas as gpd
    from shapely.geometry import box

    def put(rule):
        d = mnt_edition / "v1" / "protected"
        d.mkdir(exist_ok=True)
        gpd.GeoDataFrame({"id": ["X1"], "name": ["réserve d'essai"], "rule": [rule], "act": ["décret du 01/01/2000"],
                          "date": ["2000-01-01"], "url": ["https://exemple.fr"]},
                         geometry=[box(1001800, 6530000, 1002200, 6550000)], crs="EPSG:2154").to_file(d / "areas.fgb", driver="FlatGeobuf")
        p = mnt_edition / "v1" / "manifest.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "protected": {"bbox_l93": [1001000, 6541000, 1004000, 6542000]}}))
    return put


@pytest.mark.parametrize("rule, activity, first", [
    ("alpinism_only", "hiking", False), ("alpinism_only", "alpinism", True), ("advice", "hiking", True)])
def test_protected_area(protected_edition, rule, activity, first):
    protected_edition(rule)
    r = _across(dict(max_grade=4, activity=activity, glacier=activity == "alpinism"))
    f = r["route"] or r["routes"][0]
    assert (r["route"] is not None) == first
    a, = f["properties"]["protected_areas"]
    assert 0.38 < a["km"] < 0.9 and a["forbidden"] == (not first)
    assert (a["date"], a["url"]) == ("2000-01-01", "https://exemple.fr")
    text = next(w["message"] for w in r["warnings"] if w["code"] == "protected_area")
    assert "réserve d'essai" in text and "décret du 01/01/2000" in text
    if not first:
        assert [x["reason"] for x in f["properties"]["out_of_profile"]] == ["protected"]


def test_protected_way_round_is_taken(protected_edition):
    # un sentier traverse la reserve : on le prend, plutot que couper
    protected_edition("alpinism_only")

    def trail(bbox, tr, shape, max_grade=None):
        out = np.ones(shape, np.float32)
        r = int((tr.f - 6541300) / -tr.e)
        out[r - 3:r + 4] = 0.85
        return out
    r = _across(dict(max_grade=4), trails=trail)
    assert r["status"] == "ok" and "protected_areas" not in r["route"]["properties"]


def test_area_without_a_written_rule_stops_the_build():
    import geopandas as gpd
    from shapely.geometry import box
    b = _script("build_protected")
    out = gpd.GeoDataFrame({"id": ["FR1", "FR1", "FR3800786"]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 5, 6, 6)], crs="EPSG:2154")
    rule = {"id": "FR1", "name": "n", "rule": "advice", "act": "a", "date": "2000-01-01", "url": "u"}
    got = b.attach(out, [rule])
    assert len(got) == 1 and got.geometry[0].area == 2
    with pytest.raises(SystemExit, match="FR1"):
        b.attach(out, [])


def test_different_osm_dates_are_told(edition_dir):
    from unittest.mock import patch
    from alpineroute.routing import network
    d = edition_dir / "v1" / "osm"
    d.mkdir(parents=True)
    (edition_dir / "current.txt").write_text("v1")

    def put(vf="a.pbf", osm="a.pbf"):
        (d / "via_ferrata_ids.json").write_text(json.dumps({"source_pbf": vf, "way_ids": []}))
        (edition_dir / "v1" / "manifest.json").write_text(json.dumps({
            "osm": {"source_pbf": osm}, "network": {"source_pbf": "a.pbf", "tileset_last_modified": 5}, "n": [vf, osm]}))
    for tiles, kw, want in ((5, {}, []), (None, {}, []), (6, {}, ["tiles"]), (5, {"vf": "b.pbf"}, ["via_ferrata"]),
                            (5, {"osm": "b.pbf"}, ["trails"])):
        put(**kw)
        with patch.object(network.valhalla_client, "tiles_date", return_value=tiles):
            assert network.data_mismatch() == want


def test_reused_blocks_are_links(edition_dir):
    from unittest.mock import patch
    e = _script("_edition")
    with patch.object(e, "EDITION_DIR", str(edition_dir)):
        (edition_dir / "a" / "glaciers").mkdir(parents=True)
        (edition_dir / "a" / "glaciers" / "g.fgb").write_text("glace")
        e.write_component("a", "glaciers", {}, ["glaciers/g.fgb"])
        e.reuse("b", "a", ["glaciers"])
        assert e.verify("b") == [] and e.load_manifest("b")["glaciers"]["from"] == "a"
        assert os.path.samefile(edition_dir / "a" / "glaciers" / "g.fgb", edition_dir / "b" / "glaciers" / "g.fgb")
