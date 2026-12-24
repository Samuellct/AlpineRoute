# analyse terrain : pente, aspect, rugosite

import numpy as np
from scipy.ndimage import convolve, gaussian_filter
import logging

from alpineroute.config import NODATA_VALUE, SLOPE_SMOOTH_M
from alpineroute.utils import make_nodata_mask

logger = logging.getLogger(__name__)

SMOOTH_TRUNCATE = 4.0   # portee du noyau en sigmas, sert aussi a la marge des tuiles de l'edition


BAND_ROWS = 256         # lignes traitees a la fois : le float64 ne touche jamais la grille entiere


def _by_bands(fn, dem, halo, n_out):
    """Applique fn (-> n_out grilles float32) bande par bande. Avec halo lignes de recouvrement
    le resultat est le meme qu'en une fois, au bit pres."""
    H = dem.shape[0]
    outs = [np.empty(dem.shape, dtype=np.float32) for _ in range(n_out)]
    for r0 in range(0, H, BAND_ROWS):
        r1 = min(r0 + BAND_ROWS, H)
        a, b = max(0, r0 - halo), min(H, r1 + halo)
        for out, part in zip(outs, fn(dem[a:b])):
            out[r0:r1] = part[r0 - a:r1 - a]
    return outs


# -- lissage --

def smooth_dem(dem, resolution, sigma_m=SLOPE_SMOOTH_M):
    """Gaussienne de sigma_m metres, les px sans donnee ne comptent pas (NaN en sortie).
    Une pente brute a 1 m voit chaque bloc : versants entiers infranchissables a tort."""
    nodata = (dem == NODATA_VALUE) | np.isnan(dem)
    z = np.where(nodata, 0.0, dem).astype(np.float64)
    sigma = sigma_m / resolution
    if sigma >= 0.5:      # en dessous le noyau tient dans 1 px, rien a lisser
        z = gaussian_filter(z, sigma, mode="nearest", truncate=SMOOTH_TRUNCATE)
        if nodata.any():
            w = gaussian_filter((~nodata).astype(np.float64), sigma, mode="nearest",
                                truncate=SMOOTH_TRUNCATE)
            z = z / np.maximum(w, 1e-6)
    z[nodata] = np.nan
    return z


# -- pente/aspect (Horn) --

def compute_slope_aspect(dem, resolution):
    """Pente (deg) et aspect (deg, 0=N clockwise) via Horn kernels, sur MNT lisse."""
    halo = int(SMOOTH_TRUNCATE * SLOPE_SMOOTH_M / resolution + 0.5) + 2   # noyau gaussien + Horn
    slope_deg, aspect_deg = _by_bands(lambda z: _slope_aspect(z, resolution), dem, halo, 2)
    valid = slope_deg != NODATA_VALUE
    logger.info("slope/aspect: %d px valides, %d plats",
                np.sum(valid), np.sum(valid & (aspect_deg == NODATA_VALUE)))
    return slope_deg, aspect_deg


def _slope_aspect(dem, res):

    work = smooth_dem(dem, res)

    padded = np.pad(work, 1, mode='reflect')

    # Horn kernels
    gx_kernel = np.array([[-1, 0, 1],
                          [-2, 0, 2],
                          [-1, 0, 1]], dtype=np.float64) / (8.0 * res)

    gy_kernel = np.array([[-1, -2, -1],
                          [ 0,  0,  0],
                          [ 1,  2,  1]], dtype=np.float64) / (8.0 * res)

    # nan -> 0 pour la convolution, on masque apres
    padded_clean = np.where(np.isnan(padded), 0.0, padded)

    gx_full = convolve(padded_clean, gx_kernel, mode='constant', cval=0.0)
    gy_full = convolve(padded_clean, gy_kernel, mode='constant', cval=0.0)

    gx = gx_full[1:-1, 1:-1]
    gy = gy_full[1:-1, 1:-1]

    # pente en degres
    slope_rad = np.arctan(np.sqrt(gx**2 + gy**2))
    slope_deg = np.degrees(slope_rad).astype(np.float32)

    # aspect : 0=Nord, 90=Est, 180=Sud, 270=Ouest
    aspect_rad = np.arctan2(-gy, gx)
    aspect_deg = np.degrees(aspect_rad)
    aspect_deg = 90.0 - aspect_deg
    aspect_deg = np.mod(aspect_deg, 360.0).astype(np.float32)

    # terrain plat -> aspect indefini
    flat_mask = (gx == 0) & (gy == 0)
    aspect_deg[flat_mask] = NODATA_VALUE

    # masque nodata dilate
    mask = make_nodata_mask(dem, dilate=True)
    slope_deg[mask] = NODATA_VALUE
    aspect_deg[mask] = NODATA_VALUE
    return slope_deg, aspect_deg


# -- rugosite TRI --

def compute_roughness(dem):
    """TRI via ecart-type 3x3, NaN-aware."""
    roughness, = _by_bands(lambda z: (_roughness(z),), dem, 2, 1)
    logger.info("roughness TRI 3x3 done")
    return roughness


def _roughness(dem):
    nodata_base = (dem == NODATA_VALUE) | np.isnan(dem)
    valid_px = (~nodata_base).astype(np.float64)
    work = np.where(nodata_base, 0.0, dem.astype(np.float64))

    kernel = np.ones((3, 3), dtype=np.float64)

    count = convolve(valid_px, kernel, mode='reflect')
    count = np.maximum(count, 1.0)

    sum_z = convolve(work, kernel, mode='reflect')
    sum_z2 = convolve(work ** 2, kernel, mode='reflect')

    mean_z = sum_z / count
    variance = np.maximum(sum_z2 / count - mean_z ** 2, 0.0)
    roughness = np.sqrt(variance).astype(np.float32)

    mask = make_nodata_mask(dem, dilate=True)
    roughness[mask] = NODATA_VALUE
    return roughness
