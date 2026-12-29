# schemas Pydantic pour l'API
# source: T09 + extensions

import math
from typing import Annotated, Literal, Optional

import shapely
from pydantic import AfterValidator, BaseModel, Field, field_validator
from shapely.geometry import mapping, shape

from alpineroute.config import (
    VALID_LAT_RANGE, VALID_LON_RANGE, VALID_RESOLUTIONS,
    DEFAULT_ALTERNATIVE_ROUTES, MAX_ALTERNATIVE_ROUTES, NAME_MAX_CHARS, ZONE_MAX_POINTS, ZONE_MULT_MAX, ZONE_TYPES,
)


class HikerProfile(BaseModel):
    # cotation max T1-T6 (= sac_scale osm), glacier, escalade (via ferrata)
    max_grade: int = 2      # prudent d'office, comme dans l'interface
    glacier: bool = False
    climbing: bool = False
    activity: Literal["hiking", "alpinism"] = "hiking"     # l'alpinisme ouvre les pentes raides

    @field_validator("max_grade")
    @classmethod
    def check_grade(cls, v):
        if not (1 <= v <= 6):
            raise ValueError(f"max_grade {v} invalide, doit être entre 1 et 6")
        return v


class RouteRequest(BaseModel):
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float
    resolution: Optional[float] = None    # vide = choisie selon la taille de la zone
    month: int = 7
    acclimatized: bool = True
    n_alternatives: int = DEFAULT_ALTERNATIVE_ROUTES
    anisotropic: Optional[bool] = None    # ignore, le sens de marche compte toujours (anciens clients)
    profile: HikerProfile = HikerProfile()
    save: bool = True
    name: Optional[str] = Field(None, max_length=NAME_MAX_CHARS)

    @field_validator("start_lat", "end_lat")
    @classmethod
    def check_lat(cls, v):
        lo, hi = VALID_LAT_RANGE
        if not (lo <= v <= hi):
            raise ValueError(f"latitude {v} hors plage [{lo}, {hi}]")
        return v

    @field_validator("start_lon", "end_lon")
    @classmethod
    def check_lon(cls, v):
        lo, hi = VALID_LON_RANGE
        if not (lo <= v <= hi):
            raise ValueError(f"longitude {v} hors plage [{lo}, {hi}]")
        return v

    @field_validator("resolution")
    @classmethod
    def check_resolution(cls, v):
        if v is not None and v not in VALID_RESOLUTIONS:
            raise ValueError(f"résolution {v} invalide, acceptée: {VALID_RESOLUTIONS}")
        return v

    @field_validator("month")
    @classmethod
    def check_month(cls, v):
        if not (1 <= v <= 12):
            raise ValueError(f"month {v} invalide, doit être entre 1 et 12")
        return v

    @field_validator("n_alternatives")
    @classmethod
    def check_n_alternatives(cls, v):
        if not (0 <= v <= MAX_ALTERNATIVE_ROUTES):
            raise ValueError(f"n_alternatives doit être entre 0 et {MAX_ALTERNATIVE_ROUTES}")
        return v


# --- zones ---

def _positions(coords):
    """Positions [lon, lat] a plat, quelle que soit la profondeur."""
    if coords and isinstance(coords[0], (int, float)):
        return [coords]
    return [p for c in coords for p in _positions(c)]


def zone_geometry(geojson):
    """Polygone ou multipolygone WGS84 utilisable au calcul ; un Feature est reduit a sa geometrie."""
    geom = geojson.get("geometry") if geojson.get("type") == "Feature" else geojson
    if not isinstance(geom, dict) or geom.get("type") not in ("Polygon", "MultiPolygon"):
        raise ValueError("la zone doit être un polygone")
    try:
        pts = _positions(geom["coordinates"])
        ok = all(len(p) >= 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in p) for p in pts)
    except (KeyError, TypeError, IndexError, RecursionError):
        ok = False
    if not ok or not pts:
        raise ValueError("coordonnées de la zone illisibles")
    if len(pts) > ZONE_MAX_POINTS:
        raise ValueError(f"zone trop détaillée, {ZONE_MAX_POINTS} sommets au plus")

    def inside(lon, lat):
        return all(VALID_LON_RANGE[0] <= p[lon] <= VALID_LON_RANGE[1]
                   and VALID_LAT_RANGE[0] <= p[lat] <= VALID_LAT_RANGE[1] for p in pts)
    if not inside(0, 1):
        raise ValueError("coordonnées de la zone inversées, la longitude vient en premier" if inside(1, 0)
                         else "zone hors des Alpes et de la France")
    try:
        area = shapely.make_valid(shape({"type": geom["type"], "coordinates": geom["coordinates"]}))
    except (ValueError, TypeError, IndexError, shapely.errors.ShapelyError):
        raise ValueError("contour de la zone illisible") from None
    # un contour croise se repare en plusieurs morceaux, les lignes isolees ne servent a rien
    parts = [g for g in shapely.get_parts(shapely.get_parts(area)) if g.geom_type == "Polygon" and g.area > 0]
    if not parts:
        raise ValueError("zone sans surface")
    return mapping(parts[0] if len(parts) == 1 else shapely.multipolygons(parts))


def _zone_type(v):
    if v not in ZONE_TYPES:
        raise ValueError(f"type de zone inconnu, attendu : {', '.join(ZONE_TYPES)}")
    return v


ZoneName = Annotated[str, Field(min_length=1, max_length=NAME_MAX_CHARS)]
ZoneKind = Annotated[str, AfterValidator(_zone_type)]
ZoneMult = Annotated[float, Field(gt=0, le=ZONE_MULT_MAX, allow_inf_nan=False)]
ZoneShape = Annotated[dict, AfterValidator(zone_geometry)]


class ZoneCreate(BaseModel):
    name: ZoneName
    zone_type: ZoneKind
    cost_multiplier: ZoneMult = 100.0
    geojson: ZoneShape
    active: bool = True


class ZoneUpdate(BaseModel):
    name: Optional[ZoneName] = None
    zone_type: Optional[ZoneKind] = None
    cost_multiplier: Optional[ZoneMult] = None
    geojson: Optional[ZoneShape] = None
    active: Optional[bool] = None
