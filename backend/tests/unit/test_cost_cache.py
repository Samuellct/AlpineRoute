# tests cache surface de cout

import os
import time

import numpy as np
import pytest
from unittest.mock import patch
from rasterio.transform import Affine

from alpineroute.cost.cache import (
    cost_cache_key, get_cached_cost, save_cost_cache,
    invalidate_cache, cache_stats,
)


@pytest.fixture
def tmp_cache_dir(tmp_path):
    cache_dir = str(tmp_path / "cost_cache")
    os.makedirs(cache_dir)
    with patch("alpineroute.cost.cache.COST_CACHE_DIR", cache_dir):
        yield cache_dir


@pytest.fixture
def sample_data():
    """Donnees test pour le cache."""
    shape = (100, 120)
    rng = np.random.default_rng(42)
    return {
        "cached_base": rng.random(shape).astype(np.float32) + 1.0,
        "slope_deg": rng.random(shape).astype(np.float32) * 45,
        "dem": rng.random(shape).astype(np.float32) * 3000 + 1000,
        "glacier_mask": (rng.random(shape) > 0.9),
        "nodata_mask": (rng.random(shape) > 0.95),
        "transform": Affine(1.0, 0, 950000, 0, -1.0, 6500000),
        "bbox_l93": {"xmin": 950000, "ymin": 6499880, "xmax": 950120, "ymax": 6500000},
        "resolution": 1.0,
    }


def _save(cache_dir, data, key=None):
    """Helper: save et retourne la cle."""
    if key is None:
        key = cost_cache_key(data["bbox_l93"], data["resolution"])
    save_cost_cache(
        key, data["cached_base"], data["slope_deg"], data["dem"],
        data["glacier_mask"], data["nodata_mask"], data["transform"],
        data["bbox_l93"], data["resolution"],
    )
    return key


def test_cache_key_deterministic():
    bbox = {"xmin": 950000, "ymin": 6499000, "xmax": 951000, "ymax": 6500000}
    k1 = cost_cache_key(bbox, 1.0)
    assert k1 == cost_cache_key(bbox, 1.0)
    assert len(k1) == 16
    assert k1 != cost_cache_key(bbox, 2.0)


def test_cache_miss(tmp_cache_dir):
    result = get_cached_cost("nonexistent_key_12")
    assert result is None


def test_roundtrip(tmp_cache_dir, sample_data):
    key = _save(tmp_cache_dir, sample_data)
    loaded = get_cached_cost(key)
    assert loaded is not None
    assert np.allclose(loaded["cached_base"], sample_data["cached_base"], atol=1e-5)
    assert np.allclose(loaded["slope_deg"], sample_data["slope_deg"], atol=1e-5)
    assert np.allclose(loaded["dem"], sample_data["dem"], atol=1e-5)
    assert np.array_equal(loaded["glacier_mask"], sample_data["glacier_mask"])
    assert np.array_equal(loaded["nodata_mask"], sample_data["nodata_mask"])
    # verif transform
    assert loaded["transform"].a == sample_data["transform"].a
    assert loaded["transform"].f == sample_data["transform"].f


def test_invalidate_all(tmp_cache_dir, sample_data):
    key = _save(tmp_cache_dir, sample_data)
    assert get_cached_cost(key) is not None
    n = invalidate_cache(None)
    assert n >= 1
    assert get_cached_cost(key) is None


def test_invalidate_by_bbox(tmp_cache_dir, sample_data):
    # entry 1 - zone originale
    key1 = _save(tmp_cache_dir, sample_data)

    # entry 2 - zone differente (loin)
    data2 = dict(sample_data)
    data2["bbox_l93"] = {"xmin": 800000, "ymin": 6400000, "xmax": 800120, "ymax": 6400100}
    key2 = cost_cache_key(data2["bbox_l93"], data2["resolution"])
    _save(tmp_cache_dir, data2, key=key2)

    # invalider seulement la zone 1
    n = invalidate_cache(sample_data["bbox_l93"])
    assert n == 1
    assert get_cached_cost(key1) is None
    assert get_cached_cost(key2) is not None


def test_ttl_expiration(tmp_cache_dir, sample_data):
    key = _save(tmp_cache_dir, sample_data)
    # forcer le mtime a 91 jours dans le passe
    npz_path = os.path.join(tmp_cache_dir, f"{key}.npz")
    old_time = time.time() - 91 * 86400
    os.utime(npz_path, (old_time, old_time))
    assert get_cached_cost(key) is None


def test_cache_stats_empty(tmp_cache_dir):
    s = cache_stats()
    assert s["entries"] == 0
    assert s["total_size_mb"] == 0


def test_cache_stats_populated(tmp_cache_dir, sample_data):
    _save(tmp_cache_dir, sample_data)
    # deuxieme entry
    data2 = dict(sample_data)
    data2["resolution"] = 2.0
    key2 = cost_cache_key(data2["bbox_l93"], data2["resolution"])
    _save(tmp_cache_dir, data2, key=key2)

    s = cache_stats()
    assert s["entries"] == 2
    assert s["total_size_mb"] > 0


# ---- cle complete ----

def test_cache_key_change_with_sources():
    # une autre source de landcover = autre entree
    bbox = {"xmin": 950000, "ymin": 6499000, "xmax": 951000, "ymax": 6500000}
    k1 = cost_cache_key(bbox, 1.0)
    with patch("alpineroute.cost.cache.WORLDCOVER_URL_PATTERN", "https://ailleurs/{tile}.tif"):
        k2 = cost_cache_key(bbox, 1.0)
    assert k1 != k2


# ---- un cache chaud redonne le meme cout ----

@pytest.mark.real_cost_cache
def test_hit_gives_the_same_cost(tmp_path, _no_cost_cache):
    from alpineroute import pipeline
    from tests._synth import fake_req, make_dem, pipeline_patches, write_tif
    dem_path = write_tif(make_dem(), tmp_path / "dem.tif")
    trail = np.ones((50, 50), dtype=np.float32)
    trail[:, 20:25] = 0.85
    got = []
    # mois et acclimatation n'entrent plus dans le cout : meme entree
    for kw in ({}, {"month": 1, "acclimatized": False}):
        layers = {}
        with pipeline_patches(dem_path, get_trail_cost={"return_value": trail.copy()}):
            pipeline.run_pipeline(fake_req(**kw), layers_out=layers)
        got.append(layers["cost"][0])
    assert len([f for f in os.listdir(_no_cost_cache) if f.endswith(".npz")]) == 1
    assert np.array_equal(*got)


# ---- plafond en octets, eviction LRU ----

def _entry(seed, shape=(180, 180)):
    # pas de compression : 14 octets par px, ~0,45 Mo par entree
    rng = np.random.default_rng(seed)
    return {
        "cached_base": rng.random(shape).astype(np.float32) + 1.0,
        "slope_deg": rng.random(shape).astype(np.float32) * 45,
        "dem": rng.random(shape).astype(np.float32) * 3000 + 1000,
        "glacier_mask": rng.random(shape) > 0.9,
        "nodata_mask": rng.random(shape) > 0.95,
        "transform": Affine(1.0, 0, 950000, 0, -1.0, 6500000),
        "bbox_l93": {"xmin": 950000 + seed * 1000, "ymin": 6499800, "xmax": 950200 + seed * 1000, "ymax": 6500000},
        "resolution": 1.0,
    }


def _dir_bytes(d):
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))


def test_lru_eviction_under_1mb(tmp_cache_dir):
    with patch("alpineroute.cost.cache.COST_CACHE_MAX_MB", 1):
        ka = _save(tmp_cache_dir, _entry(1))
        kb = _save(tmp_cache_dir, _entry(2))
        # dates posees a la main : l'horloge d'un runner peut reculer entre deux ecritures
        for key, age in ((ka, 120), (kb, 60)):
            t = time.time() - age
            os.utime(os.path.join(tmp_cache_dir, f"{key}.json"), (t, t))
        assert get_cached_cost(ka) is not None   # A redevient la plus recente
        kc = _save(tmp_cache_dir, _entry(3))

        assert _dir_bytes(tmp_cache_dir) <= 1_000_000
        assert get_cached_cost(kb) is None         # B = la moins recemment utilisee
        assert get_cached_cost(ka) is not None
        assert get_cached_cost(kc) is not None


def test_no_eviction_under_cap(tmp_cache_dir):
    with patch("alpineroute.cost.cache.COST_CACHE_MAX_MB", 100):
        keys = [_save(tmp_cache_dir, _entry(i)) for i in range(3)]
    assert all(get_cached_cost(k) is not None for k in keys)


def test_hit_does_not_extend_ttl(tmp_cache_dir, sample_data):
    # l'acces touche le .json, l'age (TTL) reste celui du .npz
    key = _save(tmp_cache_dir, sample_data)
    old = time.time() - 100 * 86400
    os.utime(os.path.join(tmp_cache_dir, f"{key}.npz"), (old, old))
    assert get_cached_cost(key) is None


def test_stats_show_cap(tmp_cache_dir):
    with patch("alpineroute.cost.cache.COST_CACHE_MAX_MB", 5000):
        assert cache_stats()["max_size_mb"] == 5000


def test_default_cap_is_5_gb():
    from alpineroute import config
    assert config.COST_CACHE_MAX_MB == 5000


def test_entry_read_by_another_run_does_not_break_the_purge(tmp_cache_dir):
    from unittest.mock import patch
    from alpineroute.cost import cache
    with patch.object(cache.os, "remove", side_effect=PermissionError("en cours de lecture")):
        cache._remove_entry("abc")
