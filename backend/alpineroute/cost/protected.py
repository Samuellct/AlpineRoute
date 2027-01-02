# espaces proteges : ou quitter les sentiers est interdit pour ce profil, et ou c'est juste a signaler

import numpy as np
from rasterio.features import rasterize

from alpineroute.dem.edition import component, read_features


def load_areas(bbox_l93):
    """Espaces de l'edition qui touchent la bbox, None sans cette couche. Hors du perimetre, voir unknown_at."""
    if component("protected") is None:
        return None
    return read_features("protected/areas.fgb", bbox_l93)


def unknown_at(xy):
    """Points (L93) hors du perimetre de la couche : un espace protege peut y etre, on n'en sait rien."""
    c = component("protected")
    if c is None:
        return np.ones(len(xy), bool)
    x0, y0, x1, y1 = c["bbox_l93"]
    return (xy[:, 0] < x0) | (xy[:, 0] > x1) | (xy[:, 1] < y0) | (xy[:, 1] > y1)


def forbidden_for(rule, profile):
    """alpinism_only : hors sentier reserve a l'alpinisme. advice : simple demande du gestionnaire."""
    return rule == "alpinism_only" and getattr(profile, "activity", "hiking") != "alpinism"


def forbidden_mask(bbox_l93, transform, shape, profile):
    """Cellules ou ce profil ne doit pas quitter les sentiers, None s'il n'y en a pas."""
    areas = load_areas(bbox_l93)
    if areas is None or not len(areas):
        return None
    geoms = [g for g, r in zip(areas.geometry, areas["rule"]) if forbidden_for(r, profile)]
    if not geoms:
        return None
    return rasterize(geoms, out_shape=shape, transform=transform, dtype=np.uint8).astype(bool)
