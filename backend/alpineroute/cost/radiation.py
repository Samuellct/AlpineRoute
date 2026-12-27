# soleil sur un itineraire : position (NOAA), ombre du relief, angle d'incidence sur le versant
# rien ici n'entre dans le cout, c'est de l'affichage
# direct seulement : le diffus et le reflechi demanderaient la nebulosite et l'albedo du jour

import math

import numpy as np
import rasterio

from alpineroute.dem.edition import component, file_path

HORIZON_FILE = "horizon/horizon.tif"     # ecrit par scripts/build_horizons.py
HORIZON_STEP_DEG = 0.5
SLOT_H = 0.5                             # une valeur par demi-heure


def solar_position(day_of_year, hour_utc, lat_deg, lon_deg):
    """Position du soleil. Retourne (elevation_deg, azimuth_deg).
    Azimut: 0=Nord, 90=Est, 180=Sud, 270=Ouest (compass)."""
    # fraction d'annee en radians
    gamma = 2 * math.pi / 365.0 * (day_of_year - 1 + (hour_utc - 12) / 24.0)

    # declinaison solaire (Spencer 1971)
    decl = (0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
            - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
            - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma))

    # equation du temps (minutes)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
                        - 0.014615 * math.cos(2 * gamma) - 0.04089 * math.sin(2 * gamma))

    # angle horaire
    time_offset = eqtime + 4.0 * lon_deg  # minutes
    true_solar_time = hour_utc * 60.0 + time_offset
    ha = math.radians((true_solar_time / 4.0) - 180.0)  # deg -> rad

    lat_r = math.radians(lat_deg)

    # elevation
    sin_elev = (math.sin(lat_r) * math.sin(decl)
                + math.cos(lat_r) * math.cos(decl) * math.cos(ha))
    sin_elev = max(-1.0, min(1.0, sin_elev))
    elev = math.degrees(math.asin(sin_elev))

    # azimut
    cos_elev = math.cos(math.radians(elev))
    if cos_elev > 1e-6:
        cos_az = (math.sin(decl) - math.sin(lat_r) * sin_elev) / (math.cos(lat_r) * cos_elev)
        cos_az = max(-1.0, min(1.0, cos_az))
        az = math.degrees(math.acos(cos_az))
        if ha > 0:
            az = 360.0 - az
    else:
        az = 180.0  # soleil au zenith, azimut indetermine

    return elev, az


def mid_month_doy(month):
    """Le 15 du mois, annee non bissextile."""
    return [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334][month - 1] + 15


def utc_offset(month):
    """Heure de Paris le 15 du mois : heure d'ete d'avril a octobre."""
    return 2 if 4 <= month <= 10 else 1


def daylight(month, lat, lon):
    """(lever, coucher) en heure locale, horizon degage, soleil a -0,83 deg (refraction, rayon du disque)."""
    doy, off = mid_month_doy(month), utc_offset(month)
    up = [h / 60 + off for h in range(0, 24 * 60) if solar_position(doy, h / 60, lat, lon)[0] > -0.83]
    return up[0], up[-1]


def read_horizons(xy):
    """Horizon (n points, n directions) en degres. None hors de l'edition."""
    c = component("horizon")
    if c is None or len(xy) == 0:
        return None
    x0, y0, x1, y1 = c["bbox_l93"]
    if not (np.all(xy[:, 0] >= x0) and np.all(xy[:, 0] < x1) and np.all(xy[:, 1] > y0) and np.all(xy[:, 1] <= y1)):
        return None
    res = c["resolution_m"]
    rc = np.c_[np.ceil((y1 - xy[:, 1]) / res) - 1, (xy[:, 0] - x0) // res].astype(int).clip(0)
    out = np.empty((len(xy), c["azimuths"]), dtype=np.float32)
    with rasterio.open(file_path(HORIZON_FILE)) as ds:
        blocks = rc // ds.block_shapes[0]       # une lecture par bloc du fichier, pas par point
        for block in np.unique(blocks, axis=0):
            here = np.flatnonzero((blocks == block).all(axis=1))
            r, k = rc[here, 0], rc[here, 1]
            part = ds.read(window=((r.min(), r.max() + 1), (k.min(), k.max() + 1)))
            out[here] = part[:, r - r.min(), k - k.min()].T
    return out * c["step_deg"]


def horizon_at(horizons, azimuth):
    """Horizon dans la direction du soleil, interpole entre deux azimuts."""
    n = horizons.shape[1]
    i = (azimuth % 360.0) * n / 360.0
    a, f = int(i) % n, i - int(i)
    return horizons[:, a] * (1 - f) + horizons[:, (a + 1) % n] * f


def incidence(sun_elev, sun_az, slope_deg, aspect_deg):
    """Part du rayonnement direct recue par le versant : 1 de face, 0 en lumiere rasante ou a contre-jour."""
    zen, slope = math.radians(90.0 - sun_elev), np.radians(slope_deg)
    cos_inc = (math.cos(zen) * np.cos(slope)
               + math.sin(zen) * np.sin(slope) * np.cos(np.radians(sun_az - aspect_deg)))
    return np.maximum(cos_inc, 0.0)


def sun_table(month, lat, lon, slope_deg, aspect_deg, horizons):
    """Ensoleillement direct (0 a 1) de chaque point, une colonne par demi-heure locale de la journee."""
    doy, off = mid_month_doy(month), utc_offset(month)
    slots = int(24 / SLOT_H)
    out = np.zeros((len(slope_deg), slots), dtype=np.float32)
    for k in range(slots):
        elev, az = solar_position(doy, k * SLOT_H - off, lat, lon)
        if elev > 0:
            out[:, k] = incidence(elev, az, slope_deg, aspect_deg) * (elev > horizon_at(horizons, az))
    return out
