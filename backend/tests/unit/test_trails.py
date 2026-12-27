# tests classification + rasterisation trails OSM
import numpy as np
import geopandas as gpd
import pytest
from shapely.geometry import LineString
from rasterio.transform import from_origin

from alpineroute.config import CRS_L93, TRAIL_COST_MULTIPLIERS
from alpineroute.cost.trails import classify_trails, rasterize_trail_cost


def _make_trail_gdf(rows):
    """Helper: construit un GDF L93 a partir d'une liste de dicts (tags + coords)."""
    cols = ["geometry", "highway", "surface", "tracktype", "sac_scale", "foot", "access"]
    features = []
    for r in rows:
        coords = r.pop("coords", [(1001010, 6541990), (1001050, 6541990)])
        feat = {"geometry": LineString(coords)}
        for k in cols[1:]:
            feat[k] = r.get(k, "")
        features.append(feat)
    if not features:
        return gpd.GeoDataFrame(columns=cols, geometry="geometry", crs=CRS_L93)
    return gpd.GeoDataFrame(features, crs=CRS_L93)


# ---- classification ----

class TestClassifyTrails:
    def test_paved_surface(self):
        gdf = _make_trail_gdf([{"highway": "path", "surface": "asphalt"}])
        result = classify_trails(gdf)
        assert len(result) == 1
        assert result.iloc[0]["trail_class"] == "paved"
        assert result.iloc[0]["trail_cost"] == pytest.approx(TRAIL_COST_MULTIPLIERS["paved"])

    def test_sac_scale_t3(self):
        gdf = _make_trail_gdf([{"highway": "path", "sac_scale": "demanding_mountain_hiking"}])
        result = classify_trails(gdf)
        assert result.iloc[0]["trail_class"] == "trail_t3"
        assert result.iloc[0]["trail_cost"] == pytest.approx(TRAIL_COST_MULTIPLIERS["trail_t3"])

    def test_foot_no_excluded(self):
        gdf = _make_trail_gdf([{"highway": "path", "foot": "no"}])
        result = classify_trails(gdf)
        assert len(result) == 0

    def test_motorway_filtered(self):
        gdf = _make_trail_gdf([{"highway": "motorway"}])
        result = classify_trails(gdf)
        assert len(result) == 0

    def test_priority_sac_over_highway(self):
        # sac_scale=hiking doit prendre le dessus sur highway=path
        gdf = _make_trail_gdf([{"highway": "path", "sac_scale": "hiking"}])
        result = classify_trails(gdf)
        assert result.iloc[0]["trail_class"] == "trail_t1t2"
        assert result.iloc[0]["trail_cost"] == pytest.approx(TRAIL_COST_MULTIPLIERS["trail_t1t2"])

    def test_track_grades(self):
        gdf = _make_trail_gdf([
            {"highway": "track", "tracktype": "grade1"},
            {"highway": "track", "tracktype": "grade5"},
        ])
        result = classify_trails(gdf)
        classes = result["trail_class"].tolist()
        assert "gravel" in classes
        assert "track_soft" in classes

    def test_default_path(self):
        gdf = _make_trail_gdf([{"highway": "path"}])
        result = classify_trails(gdf)
        assert result.iloc[0]["trail_class"] == "trail_default"
        assert result.iloc[0]["trail_cost"] == pytest.approx(TRAIL_COST_MULTIPLIERS["trail_default"])

    def test_empty_input(self):
        gdf = _make_trail_gdf([])
        result = classify_trails(gdf)
        assert len(result) == 0


# ---- rasterisation ----

class TestRasterizeTrailCost:
    def test_trail_pixels_have_cost(self, fake_transform):
        # sentier horizontal au milieu de la grille
        line = LineString([(1001002, 6541990), (1001018, 6541990)])
        cost_val = TRAIL_COST_MULTIPLIERS["trail_default"]
        gdf = gpd.GeoDataFrame(
            [{"geometry": line, "trail_class": "trail_default", "trail_cost": cost_val}],
            crs=CRS_L93,
        )
        result = rasterize_trail_cost(gdf, fake_transform, (20, 20))
        # qqpart sur la ligne y a du < 1.0
        assert np.any(result < 1.0)
        assert np.min(result[result < 1.0]) == pytest.approx(cost_val)

    def test_ground_next_to_a_trail_is_neutral(self):
        # l'ancienne penalite x5 a 8 m du sentier empechait d'en sortir
        line = LineString([(1001035, 6541960), (1001045, 6541960)])
        gdf = gpd.GeoDataFrame(
            [{"geometry": line, "trail_class": "road", "trail_cost": TRAIL_COST_MULTIPLIERS["road"]}],
            crs=CRS_L93,
        )
        result = rasterize_trail_cost(gdf, from_origin(1001000.0, 6542000.0, 1.0, 1.0), (80, 80))
        assert set(np.unique(result)) == {np.float32(TRAIL_COST_MULTIPLIERS["road"]), 1.0}

    def test_off_trail_far_neutral(self, fake_transform):
        # sentier tout en bas, pixels du haut (loin) doivent etre 1.0
        line = LineString([(1001002, 6541982), (1001018, 6541982)])
        gdf = gpd.GeoDataFrame(
            [{"geometry": line, "trail_class": "paved", "trail_cost": TRAIL_COST_MULTIPLIERS["paved"]}],
            crs=CRS_L93,
        )
        result = rasterize_trail_cost(gdf, fake_transform, (20, 20))
        # premiere ligne (y=6542000 -> row 0, loin du sentier) doit etre 1.0
        assert np.all(result[0, :] == 1.0)

    def test_empty_gdf_all_ones(self, fake_transform):
        gdf = gpd.GeoDataFrame(
            columns=["geometry", "trail_class", "trail_cost"], crs=CRS_L93
        )
        result = rasterize_trail_cost(gdf, fake_transform, (20, 20))
        assert np.all(result == 1.0)


def test_trails_above_the_grade_are_bare_ground(monkeypatch):
    import geopandas as gpd
    from rasterio.transform import from_origin
    from shapely.geometry import LineString
    from alpineroute.cost import trails
    gdf = gpd.GeoDataFrame({"trail_class": ["trail_t2", "trail_t5"], "trail_cost": [0.85, 0.9]},
                           geometry=[LineString([(0, 90), (100, 90)]), LineString([(0, 20), (100, 20)])], crs="EPSG:2154")
    monkeypatch.setattr(trails, "load_trails", lambda b: gdf)
    monkeypatch.setattr(trails, "classify_trails", lambda g: g)
    tr = from_origin(0, 100, 5, 5)
    full = trails.get_trail_cost({}, tr, (20, 20))
    t4 = trails.get_trail_cost({}, tr, (20, 20), max_grade=4)
    assert (full[16] < 1).all() and (t4[16] == 1).all()
    assert (t4[2] < 1).all()
