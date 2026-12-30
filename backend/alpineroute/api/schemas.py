# reponses de l'API : ce que recoit un client. Champ absent = sans objet pour ce trace, null = inconnu

from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Out(BaseModel):
    # un champ ajoute plus tard ne casse pas un ancien client
    model_config = ConfigDict(extra="allow")


class Error(Out):
    code: str = Field(description="Code stable, à tester côté client")
    detail: str = Field(description="Phrase à montrer")


Activity = Literal["hiking", "alpinism"]
Reason = Literal["grade", "via_ferrata", "glacier", "slope", "zone", "unverified_slope", "protected", "drawn"]
Position = Annotated[list[Optional[float]], Field(min_length=2, max_length=3, description="lon, lat, altitude (null si inconnue)")]
Span = Annotated[list[float], Field(min_length=2, max_length=2, description="de, à, en km")]


# --- itineraire ---

class Warning(Out):
    code: str
    message: str
    reasons: list[str] = []
    layers: list[str] = []


class ProfileReason(Out):
    reason: Reason
    km: float


class SteepPassage(Out):
    from_km: float
    to_km: float
    length_m: int
    max_deg: int
    on_trail: bool
    very_steep: list[Span]
    heights_m: list[Optional[int]] = []


class GradedPart(Out):
    from_km: float
    to_km: float
    sac_scale: int = Field(description="1 à 6 = T1 à T6, 0 = sans cotation")
    ungraded: bool = False


class ProtectedArea(Out):
    name: str
    km: float
    rule: str
    forbidden: bool
    act: str
    date: str
    url: str


class Duration(Out):
    activity: Activity
    moving_h: float
    p25_h: float
    p50_h: float
    p75_h: float
    p90_h: float


class Daylight(Out):
    month: int
    sunrise_h: float
    sunset_h: float


class SunPart(Out):
    from_km: float
    to_km: float
    at: float
    sun: list[float]


class Sun(Out):
    slot_h: float
    segments: list[SunPart]


class RouteProperties(Out):
    rank: int = Field(ge=1, description="Place dans la liste, 1 = premier. Ne dit rien du terrain")
    distance_km: float
    dplus_m: int
    dminus_m: int
    n_points: int
    duration: Optional[Duration] = None
    daylight: Optional[Daylight] = None
    sun: Optional[Sun] = None
    strategy: Optional[str] = None
    variant_name: Optional[str] = None
    out_of_profile: list[ProfileReason] = []
    warnings: list[Warning] = []
    steep_passages: list[SteepPassage] = []
    sac_scale_segments: list[GradedPart] = []
    ungraded_km: Optional[float] = None
    glacier_pct: Optional[float] = Field(None, description="null : contours indisponibles")
    glacier_km: Optional[float] = None
    glacier_years: Optional[list[int]] = None
    drawn_km: Optional[float] = None
    drawn_spans: list[Span] = []
    coarse_km: Optional[float] = None
    unverified_km: Optional[float] = None
    flat_km: Optional[float] = None
    protected_areas: list[ProtectedArea] = []
    resolution_m: Optional[float] = None
    elevation_source: Optional[str] = None
    gpx_sources: list[str] = []
    transition_point: Optional[list[float]] = None
    transition_points: list[list[float]] = []
    n_bridges: Optional[int] = None
    cost_total: Optional[float] = None


class LineString(Out):
    type: Literal["LineString"]
    coordinates: list[Position]


class RouteFeature(Out):
    type: Literal["Feature"]
    geometry: LineString
    properties: RouteProperties


class Fallback(Out):
    from_: Optional[str] = Field(None, alias="from")
    to: str
    reason: str


class Decision(Out):
    branch: Optional[str]
    reason: str
    fallbacks: list[Fallback]


class RouteResult(Out):
    status: Literal["ok", "out_of_profile"]
    route: Optional[RouteFeature] = Field(description="Premier choix ; null si rien ne tient dans le profil")
    routes: list[RouteFeature] = Field([], description="Tous les itinéraires, quand il y en a plusieurs ou aucun dans le profil")
    n_routes: Optional[int] = None
    computation_time_s: float
    strategy: str
    decision: Decision
    coverage: Optional[str] = None
    valhalla_available: Optional[bool] = None
    layers_used: list[str] = []
    degraded_layers: list[str] = []
    warnings: list[Warning] = []
    saved_route_id: Optional[int] = None
    dem_source: Optional[str] = Field(None, description="Absent d'un itinéraire tout en réseau")
    dem_resolution_m: Optional[float] = None
    snap_start_m: Optional[float] = None
    snap_end_m: Optional[float] = None
    job_id: Optional[str] = None
    dev_layers: list[str] = []


# --- calcul suivi ---

class JobCreated(Out):
    job_id: str


class JobState(Out):
    """État d'un calcul, et message du flux : le même objet."""
    status: Literal["queued", "running", "completed", "error", "cancelled"]
    progress: int = Field(ge=0, le=100)
    step: str
    message: str
    seq: int = Field(description="Numéro du message, aussi l'id de l'événement")
    code: Optional[str] = Field(None, description="Code d'erreur si status = error")
    result: Optional[RouteResult] = Field(None, description="Si status = completed")


# --- historique, zones, traces ---

class RouteSummary(Out):
    id: int
    created_at: str
    name: Optional[str]
    start_lat: float
    start_lon: float
    end_lat: float
    end_lon: float
    dem_source: str
    dem_resolution: float
    season_month: int
    acclimatized: int
    distance_m: Optional[float]
    dplus_m: Optional[float]
    dminus_m: Optional[float]
    glacier_pct: Optional[float]
    cost_total: Optional[float]
    computation_time_s: Optional[float]


class RouteDetail(RouteSummary):
    geojson: Optional[RouteFeature]
    warnings: list[Warning]


class RouteList(Out):
    routes: list[RouteSummary]
    count: int


class Done(Out):
    status: Literal["created", "updated", "deleted"]
    id: int


class Zone(Out):
    id: int
    created_at: str
    name: str
    zone_type: str
    cost_multiplier: float
    geojson: dict[str, Any]
    active: int


class ZoneList(Out):
    zones: list[Zone]
    count: int


class TerrainSegment(Out):
    id: int
    gpx_path: str = Field(description="Nom de la trace dans la bibliothèque")
    start_name: Optional[str]
    end_name: Optional[str]
    segment_type: Optional[str]
    trail_cost: Optional[float]
    distance_m: Optional[float]
    dplus_m: Optional[float]
    start_lat: Optional[float]
    start_lon: Optional[float]
    end_lat: Optional[float]
    end_lon: Optional[float]
    notes: Optional[str]
    created_at: str


class TerrainSegmentList(Out):
    segments: list[TerrainSegment]
    count: int


class AlpineRoute(Out):
    id: int
    gpx_path: str = Field(description="Nom de la trace dans la bibliothèque")
    massif: Optional[str]
    summit: Optional[str]
    voie: Optional[str]
    grade: Optional[str]
    grade_ord: Optional[int]
    distance_m: Optional[float]
    dplus_m: Optional[float]
    start_lat: Optional[float]
    start_lon: Optional[float]
    end_lat: Optional[float]
    end_lon: Optional[float]
    notes: Optional[str]
    created_at: str


class AlpineRouteDetail(AlpineRoute):
    geojson: Optional[dict[str, Any]]


class AlpineRouteList(Out):
    routes: list[AlpineRoute]
    count: int


class Summit(Out):
    summit: Optional[str]
    massif: Optional[str]
    route_count: int
    grades: Optional[str]


class SummitList(Out):
    summits: list[Summit]
    count: int


class FeatureCollection(Out):
    type: Literal["FeatureCollection"]
    features: list[dict[str, Any]]


class Place(Out):
    display_name: str
    lat: str
    lon: str


class PlaceList(Out):
    results: list[Place]


class Health(Out):
    status: Literal["ok"]


# --- administration ---

class IndexReloaded(Out):
    status: Literal["ok"]


class CacheCleared(Out):
    status: Literal["ok"]
    invalidated: int


class CacheStats(Out):
    pass
