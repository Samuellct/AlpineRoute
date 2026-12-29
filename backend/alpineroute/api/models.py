# schemas Pydantic pour l'API
# source: T09 + extensions

from pydantic import BaseModel, field_validator
from typing import Literal, Optional

from alpineroute.config import (
    VALID_LAT_RANGE, VALID_LON_RANGE, VALID_RESOLUTIONS,
    DEFAULT_ALTERNATIVE_ROUTES, MAX_ALTERNATIVE_ROUTES, ZONE_TYPES,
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
    name: Optional[str] = None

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


class ZoneCreate(BaseModel):
    name: str
    zone_type: str
    cost_multiplier: float = 100.0
    geojson: dict
    active: bool = True

    @field_validator("zone_type")
    @classmethod
    def check_zone_type(cls, v):
        if v not in ZONE_TYPES:
            raise ValueError(f"zone_type '{v}' invalide, acceptée: {ZONE_TYPES}")
        return v


class ZoneUpdate(BaseModel):
    name: Optional[str] = None
    zone_type: Optional[str] = None
    cost_multiplier: Optional[float] = None
    geojson: Optional[dict] = None
    active: Optional[bool] = None

    @field_validator("zone_type")
    @classmethod
    def check_zone_type(cls, v):
        if v is not None and v not in ZONE_TYPES:
            raise ValueError(f"zone_type '{v}' invalide, acceptée: {ZONE_TYPES}")
        return v
