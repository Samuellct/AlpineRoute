# tests cache surface de cout

import os
import time
import tempfile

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
        "month": 7,
    }


def _save(cache_dir, data, key=None):
    """Helper: save et retourne la cle."""
    if key is None:
        key = cost_cache_key(data["bbox_l93"], data["resolution"], data["month"])
    save_cost_cache(
        key, data["cached_base"], data["slope_deg"], data["dem"],
        data["glacier_mask"], data["nodata_mask"], data["transform"],
        data["bbox_l93"], data["resolution"], data["month"],
    )
    return key


def test_cache_key_deterministic():
    bbox = {"xmin": 950000, "ymin": 6499000, "xmax": 951000, "ymax": 6500000}
    k1 = cost_cache_key(bbox, 1.0, 7)
    k2 = cost_cache_key(bbox, 1.0, 7)
    assert k1 == k2
    assert len(k1) == 16
    # mois different = cle differente
    k3 = cost_cache_key(bbox, 1.0, 1)
    assert k3 != k1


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
    key2 = cost_cache_key(data2["bbox_l93"], data2["resolution"], data2["month"])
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
    data2["month"] = 1
    key2 = cost_cache_key(data2["bbox_l93"], data2["resolution"], data2["month"])
    _save(tmp_cache_dir, data2, key=key2)

    s = cache_stats()
    assert s["entries"] == 2
    assert s["total_size_mb"] > 0


# ---- cle complete (acclimatized + sources) ----

def test_cache_key_acclimatized():
    bbox = {"xmin": 950000, "ymin": 6499000, "xmax": 951000, "ymax": 6500000}
    k_acc = cost_cache_key(bbox, 1.0, 7, acclimatized=True)
    k_non = cost_cache_key(bbox, 1.0, 7, acclimatized=False)
    assert k_acc != k_non


def test_cache_key_change_with_sources():
    # une autre source de landcover = autre entree
    bbox = {"xmin": 950000, "ymin": 6499000, "xmax": 951000, "ymax": 6500000}
    k1 = cost_cache_key(bbox, 1.0, 7, acclimatized=True)
    with patch("alpineroute.cost.cache.WORLDCOVER_URL_PATTERN", "https://ailleurs/{tile}.tif"):
        k2 = cost_cache_key(bbox, 1.0, 7, acclimatized=True)
    assert k1 != k2


# ---- exp A : le hit ne doit pas melanger acclimate / non acclimate ----

def _run_cost(dem_path, acc, trail=None):
    from alpineroute import pipeline
    from tests._synth import pipeline_patches, fake_req
    over = {}
    if trail is not None:
        over["get_trail_cost"] = {"return_value": trail.copy()}
    layers = {}
    with pipeline_patches(dem_path, **over):
        pipeline.run_pipeline(fake_req(acclimatized=acc), layers_out=layers)
    return layers["cost"][0].copy()


def _rel_err(a, b):
    v = (b > 0) & (b != -9999)
    return float(np.max(np.abs(a[v] - b[v]) / b[v]))


@pytest.mark.real_cost_cache
def test_hit_other_acclimatized_gives_truth(tmp_path, _no_cost_cache):
    import shutil
    from tests._synth import make_dem, write_tif
    dem_path = write_tif(make_dem(), tmp_path / "dem.tif")

    _run_cost(dem_path, True)                 # remplit le cache (acclimate)
    got = _run_cost(dem_path, False)          # demande non acclimate
    shutil.rmtree(_no_cost_cache)
    truth = _run_cost(dem_path, False)        # verite, cache vide
    assert _rel_err(got, truth) < 1e-6


@pytest.mark.real_cost_cache
def test_hit_trail_altitude_uses_acclimatized(tmp_path, _no_cost_cache):
    # branche hit : l'altitude sur sentier doit suivre req.acclimatized
    from tests._synth import make_dem, write_tif
    dem_path = write_tif(make_dem(), tmp_path / "dem.tif")
    trail = np.ones((50, 50), dtype=np.float32)
    trail[:, 20:25] = 0.5

    truth = _run_cost(dem_path, False, trail)     # miss
    assert os.listdir(_no_cost_cache)             # cache ecrit
    hit = _run_cost(dem_path, False, trail)       # hit
    assert _rel_err(hit, truth) < 1e-6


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
        "month": 7,
    }


def _dir_bytes(d):
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))


def test_lru_eviction_under_1mb(tmp_cache_dir):
    with patch("alpineroute.cost.cache.COST_CACHE_MAX_MB", 1):
        ka = _save(tmp_cache_dir, _entry(1))
        time.sleep(0.05)
        kb = _save(tmp_cache_dir, _entry(2))
        time.sleep(0.05)
        assert get_cached_cost(ka) is not None   # A redevient la plus recente
        time.sleep(0.05)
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
