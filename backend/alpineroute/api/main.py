# API FastAPI : calcul suivi, historique, zones, traces
# adresses sous /v1, contrat dans docs/openapi.json (scripts/export_openapi.py)

import os
import json
import asyncio
import logging
import math
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import APIRouter, FastAPI, Header, Query
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import StreamingResponse, Response, FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from alpineroute.config import (
    DEM_CACHE_DIR, COST_CACHE_DIR, DB_PATH, CORS_ORIGINS, CRS_WGS84,
    JOB_WORKERS, JOB_QUEUE, JOB_TTL_S, DEV_LAYERS, ALLOWED_HOSTS, MAX_BODY_BYTES, GLACIER_BBOX_MAX_DEG, SNOW_WATCH,
)
from alpineroute.api.library import library_geojson
from alpineroute.api.guard import WriteGuard
from alpineroute.api.models import LineRequest, RouteRequest, ZoneCreate, ZoneUpdate
from alpineroute.api import schemas as out
from alpineroute.api.jobs import FINISHED, JobStore, BusyError
from alpineroute.api.layers import render_layer
from alpineroute.api import tiles
from alpineroute import geocode
from alpineroute.calc_scope import checkpoint
from alpineroute.evaluate import evaluate
from alpineroute.gpx_export import to_gpx
from alpineroute.pipeline import run_pipeline
from alpineroute.snow import scenes
from alpineroute.stages.surface import BLOCK_TEXT
from alpineroute.utils import (
    PointOutOfBoundsError, DownloadError, DataNotFoundError, ValhallaError, GridTooLargeError,
    RouteNotFoundError,
)
from alpineroute.cost.glacier import load_glaciers
from alpineroute.db.schema import init_db
from alpineroute.db.crud import (
    get_route, list_routes, delete_route, save_zone, list_zones, get_zone, update_zone, delete_zone,
    list_alpine_routes, get_alpine_route, list_summits, get_alpine_routes_geojson,
    list_terrain_segments, get_terrain_segments_geojson,
)
from alpineroute.alpine.index import reload_index
from alpineroute.alpine.routes import gpx_path as resolve_gpx
from alpineroute.routing.network import data_mismatch, valhalla_available

logger = logging.getLogger(__name__)

# file de calcul bornee + jobs SSE (purges apres JOB_TTL_S)
jobs = JobStore(JOB_WORKERS, JOB_QUEUE, JOB_TTL_S)


# version du contrat, pas de l'app : majeure pour une rupture, mineure pour un ajout
API_VERSION = "1.0.0"

@asynccontextmanager
async def lifespan(app):
    # config logging applicatif (uvicorn ne configure que ses propres loggers)
    log_level = os.environ.get("ALPINEROUTE_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(level=getattr(logging, log_level, logging.INFO),
                        format="%(levelname)s %(name)s: %(message)s")

    os.makedirs(DEM_CACHE_DIR, exist_ok=True)
    os.makedirs(COST_CACHE_DIR, exist_ok=True)
    init_db()
    # sync traces GPX au demarrage
    try:
        result = reload_index()
        logger.info("alpine index: %s", result)
    except Exception as e:
        logger.warning("alpine index load: %s", e)
    if valhalla_available() and (diff := data_mismatch()):
        logger.warning("donnees OSM de dates differentes (%s) : refaire l'edition ou les tuiles", ", ".join(diff))
    logger.info("AlpineRoute API %s ready", API_VERSION)
    watching = scenes.start() if SNOW_WATCH else None
    yield
    if watching is not None:
        watching.set()
    jobs.clear()
    jobs.shutdown()


app = FastAPI(title="Izardo", version=API_VERSION, lifespan=lifespan)

_ERRORS = {"4XX": {"model": out.Error, "description": "Demande refusée"},
           "5XX": {"model": out.Error, "description": "Panne du serveur ou d'une source"}}
# exclude_unset : un champ absent du calcul reste absent
_JSON = dict(response_model_exclude_unset=True)
api = APIRouter(responses=_ERRORS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)
# le flux d'evenements n'est jamais compresse (starlette l'exclut)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(WriteGuard, origins=CORS_ORIGINS, max_body=MAX_BODY_BYTES)
# en dernier donc devant : un nom de domaine qui pointe sur 127.0.0.1 ne passe pas
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)


# ---- Calculate ----

@app.get("/health", response_model=out.Health)
async def health():
    return {"status": "ok"}


# textes montres a l'utilisateur, par code (jamais str(e) d'une erreur interne)
_ERROR_TEXT = {
    "dem_unavailable": "Le modèle de terrain IGN est indisponible pour le moment. Réessayer plus tard.",
    "download_failed": "Une source de données est indisponible pour le moment. Réessayer plus tard.",
    "data_unavailable": "Données de terrain manquantes sur le serveur.",
    "network_unavailable": "Le routage sur sentiers est indisponible pour le moment.",
    "point_out_of_bounds": "Point de départ ou d'arrivée hors de la zone de calcul.",
    "internal_error": "Erreur interne du calcul.",
    "no_route": "Aucun itinéraire trouvé entre ces deux points.",
    "geocode_unavailable": "La recherche de lieu est indisponible pour le moment. Réessayer plus tard.",
    "invalid_request": "Demande de calcul refusée.",
    "glaciers_unavailable": "Contours des glaciers indisponibles pour le moment.",
    "reload_failed": "Relecture des traces impossible, voir le journal du serveur.",
    "busy": "Serveur occupé, réessayer dans une minute.",
}


class Refused(Exception):
    """Reponse d'erreur : statut http, code stable, phrase a montrer."""

    def __init__(self, status, code, text):
        super().__init__(text)
        self.status, self.code, self.text = status, code, text


def _error_info(e):
    """exception -> (statut http, code, texte lisible)."""
    code = getattr(e, "code", None)
    if isinstance(e, Refused):
        return e.status, e.code, e.text
    if isinstance(e, BusyError):
        return 429, e.code, _ERROR_TEXT[e.code]
    if isinstance(e, GridTooLargeError):
        return 400, e.code, str(e)  # message utile (resolution conseillee), sans url
    if isinstance(e, PointOutOfBoundsError):
        return 400, e.code, _ERROR_TEXT[e.code]
    if isinstance(e, RouteNotFoundError):
        if e.blocked:
            km = str(e.blocked["km"]).replace(".", ",")
            return 422, e.code, f"Aucun itinéraire trouvé entre ces deux points. Bloqué par {BLOCK_TEXT[e.blocked['reason']]} au km {km}."
        return 422, e.code, _ERROR_TEXT[e.code]
    if isinstance(e, (DownloadError, DataNotFoundError, ValhallaError)):
        return 502, code, _ERROR_TEXT.get(code, _ERROR_TEXT["download_failed"])
    if isinstance(e, ValueError):
        return 400, "invalid_request", _ERROR_TEXT["invalid_request"]
    return 500, "internal_error", _ERROR_TEXT["internal_error"]


def _error_response(e):
    status, code, text = _error_info(e)
    return JSONResponse(status_code=status, content={"detail": text, "code": code})


@app.exception_handler(Refused)
async def _refused(request, exc):
    return _error_response(exc)


_HTTP_CODE = {404: ("not_found", "Adresse inconnue."), 405: ("method_not_allowed", "Méthode refusée à cette adresse.")}


@app.exception_handler(StarletteHTTPException)
async def _http_error(request, exc):
    code, text = _HTTP_CODE.get(exc.status_code, ("invalid_request", _ERROR_TEXT["invalid_request"]))
    return JSONResponse(status_code=exc.status_code, content={"detail": text, "code": code}, headers=exc.headers)


@app.exception_handler(Exception)
async def _crash(request, exc):
    # la trace part au journal, jamais au client
    return JSONResponse(status_code=500, content={"detail": _ERROR_TEXT["internal_error"], "code": "internal_error"})


# noms des champs pour un refus de saisie
_FIELD_TEXT = {
    "name": "nom", "zone_type": "type de zone", "cost_multiplier": "multiplicateur", "geojson": "contour de la zone",
    "start_lat": "départ", "start_lon": "départ", "end_lat": "arrivée", "end_lon": "arrivée",
    "month": "mois", "date": "date", "conditions": "conditions du jour", "n_alternatives": "nombre d'itinéraires", "max_grade": "cotation",
    "max_slope_deg": "pente maximale", "max_step_m": "hauteur des ressauts", "pace": "allure",
}


@app.exception_handler(RequestValidationError)
async def _validation_error(request, exc):
    # une phrase au lieu de la liste pydantic, et jamais la valeur recue (5 Mo, NaN...)
    texts = []
    for e in exc.errors():
        cause = (e.get("ctx") or {}).get("error")
        field = next((_FIELD_TEXT[x] for x in reversed(e["loc"]) if x in _FIELD_TEXT), None)
        texts.append(str(cause) if isinstance(cause, ValueError) else f"valeur refusée ({field or e['loc'][-1]})")
    text = " ; ".join(dict.fromkeys(texts))
    return JSONResponse(status_code=422, content={"detail": f"Saisie refusée : {text[:500]}.", "code": "invalid_input"})


# ---- Recherche de lieu ----

# def sync : tourne dans le threadpool, le verrou 1 req/s peut dormir sans bloquer la boucle
@api.get("/geocode", response_model=out.PlaceList, **_JSON)
def api_geocode(q: str = Query(..., min_length=3, max_length=200)):
    try:
        return {"results": geocode.search(q)}
    except DownloadError as e:
        logger.warning("geocode fail: %s", e)
        return _error_response(e)


@api.post("/calculate", response_model=out.RouteResult, **_JSON)
async def calculate(req: RouteRequest):
    try:
        result = await asyncio.wrap_future(jobs.run(run_pipeline, req))
    except Exception as e:
        status, code, _ = _error_info(e)
        if status >= 500:
            logger.exception("pipeline error (%s)", code)
        else:
            logger.info("pipeline refuse (%s): %s", code, e)
        return _error_response(e)
    return result


@api.post("/evaluate", response_model=out.Evaluation, **_JSON)
async def api_evaluate(req: LineRequest):
    """Tronçons, motifs hors profil et avertissements d'une ligne fournie. Sa géométrie n'est pas recalculée."""
    try:
        return await asyncio.wrap_future(jobs.run(evaluate, req))
    except ValueError as e:
        raise Refused(422, "invalid_line", f"Saisie refusée : {e}.") from e
    except BusyError as e:
        return _error_response(e)


# -- SSE async --

def _calc_job(req):
    """Travail d'un job : pipeline, puis calques dev rendus et gardes avec le job."""
    def work(job_id):
        def _progress_cb(pct, step):
            checkpoint()
            jobs.update(job_id, progress=pct, step=step, message=f"{step} ({pct}%)")

        grids = {} if DEV_LAYERS else None
        try:
            result = run_pipeline(req, progress_callback=_progress_cb, layers_out=grids)
            layers = {}
            for kind, (grid, bbox) in (grids or {}).items():
                png = render_layer(kind, grid, bbox)
                if png is not None:
                    layers[kind] = png
            grids = None
            result = {**result, "job_id": job_id}
            if layers:
                result["dev_layers"] = sorted(layers)
            jobs.update(job_id, progress=100, step="done", message="Terminé",
                        status="completed", result=result, layers=layers)
        except Exception as e:
            logger.exception("pipeline error job %s", job_id)
            _, code, text = _error_info(e)
            jobs.update(job_id, status="error", message=text, code=code)
    return work


# champs du job que voit le client
_JOB_FIELDS = ("status", "progress", "step", "message", "seq", "code", "result")


def _job_state(job):
    return {k: job[k] for k in _JOB_FIELDS if k in job}


def _known_job(job):
    if job is None:
        raise Refused(404, "job_not_found", "Calcul inconnu ou expiré.")
    return _job_state(job)


@api.post("/jobs", status_code=202, response_model=out.JobCreated)
async def calculate_async(req: RouteRequest):
    try:
        job_id = jobs.submit(_calc_job(req))
    except BusyError as e:
        logger.info("calcul refuse: file pleine (%d)", jobs.active)
        return _error_response(e)
    return {"job_id": job_id}


@api.get("/jobs/{job_id}", response_model=out.JobState, **_JSON)
def api_job(job_id: str):
    return _known_job(jobs.get(job_id))


@api.delete("/jobs/{job_id}", response_model=out.JobState, **_JSON)
def api_cancel_job(job_id: str):
    """Annule. Un calcul en attente rend sa place tout de suite, un calcul en cours à son prochain point d'arrêt."""
    return _known_job(jobs.cancel(job_id))


@api.get("/jobs/{job_id}/events", response_class=StreamingResponse, responses={200: {
    "description": "Un message JobState à chaque changement, puis fin du flux. id = seq",
    "content": {"text/event-stream": {"schema": {"$ref": "#/components/schemas/JobState"}}}}})
async def api_job_events(job_id: str, last_event_id: Optional[str] = Header(None)):
    """Chaque message porte tout l'état : après une coupure, le premier reçu suffit. `Last-Event-ID` évite de relire le dernier."""
    async def gen():
        seen = int(last_event_id) if (last_event_id or "").isdigit() else 0
        first = jobs.get(job_id)
        # serveur relance ou calcul deja lu en entier : on redit la fin plutot que de se taire
        if first is not None and (seen > first["seq"] or first["status"] in FINISHED):
            seen = 0
        while True:
            job = jobs.get(job_id)
            if job is None:
                error = {"code": "job_not_found", "detail": "Calcul inconnu ou expiré."}
                yield f"event: error\ndata: {json.dumps(error)}\n\n"
                break
            if job["seq"] > seen:
                seen = job["seq"]
                yield f"id: {seen}\ndata: {json.dumps(_job_state(job))}\n\n"
                if job["status"] in FINISHED:
                    break
            await asyncio.sleep(0.2)

    return StreamingResponse(
        gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- Calques dev du job (cout, altitude), ALPINEROUTE_DEV_LAYERS=1 ---

@api.get("/jobs/{job_id}/layers/{kind}", response_class=Response, responses={200: {
    "description": "Image du calque, bornes dans les en-têtes X-Bounds-*", "content": {"image/png": {}}}})
async def api_job_layer(job_id: str, kind: str):
    job = jobs.get(job_id) if DEV_LAYERS else None
    layer = (job or {}).get("layers", {}).get(kind)
    if layer is None:
        raise Refused(404, "layer_not_found", "Calque indisponible pour ce calcul.")
    b = layer["bounds"]
    return Response(
        content=layer["png"],
        media_type="image/png",
        headers={
            "X-Bounds-South": str(b["south"]), "X-Bounds-North": str(b["north"]),
            "X-Bounds-West": str(b["west"]), "X-Bounds-East": str(b["east"]),
            "Cache-Control": "no-cache",
        },
    )


# Routes CRUD

@api.get("/routes", response_model=out.RouteList, **_JSON)
async def api_list_routes(
    lon_min: Optional[float] = Query(None),
    lat_min: Optional[float] = Query(None),
    lon_max: Optional[float] = Query(None),
    lat_max: Optional[float] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    min_distance_m: Optional[float] = Query(None),
    max_distance_m: Optional[float] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    bbox = None
    if all(v is not None for v in [lon_min, lat_min, lon_max, lat_max]):
        bbox = {"lon_min": lon_min, "lat_min": lat_min,
                "lon_max": lon_max, "lat_max": lat_max}

    rows = list_routes(DB_PATH, bbox=bbox, date_from=date_from,
                       date_to=date_to, min_distance=min_distance_m,
                       max_distance=max_distance_m,
                       limit=limit, offset=offset)
    return {"routes": rows, "count": len(rows)}


def _saved_route(route_id):
    """Itineraire enregistre, dans le vocabulaire d'aujourd'hui quelle que soit la version qui l'a ecrit."""
    row = get_route(DB_PATH, route_id)
    if row is None:
        raise Refused(404, "route_not_found", "Itinéraire introuvable.")
    for k in ("time_tobler_h", "elevation_profile", "load_kg", "landcover_source"):
        row.pop(k, None)
    try:
        feature = json.loads(row["geojson"] or "null")
    except json.JSONDecodeError:
        logger.warning("geojson illisible, itineraire %d", route_id)
        feature = None
    if feature:
        props = feature["properties"]
        for k in ("route_index", "is_optimal", "time_tobler_h"):
            props.pop(k, None)
        props.setdefault("rank", 1)
        for s in props.get("segments") or []:
            s["objective_hazards"] = "not_assessed"     # avant la 2.19, "rien de releve" s'y lisait
    row["geojson"] = feature
    return row


@api.get("/routes/{route_id}", response_model=out.RouteDetail, **_JSON)
async def api_get_route(route_id: int):
    return _saved_route(route_id)


@api.delete("/routes/{route_id}", response_model=out.Done)
async def api_delete_route(route_id: int):
    ok = delete_route(DB_PATH, route_id)
    if not ok:
        raise Refused(404, "route_not_found", "Itinéraire introuvable.")
    return {"status": "deleted", "id": route_id}


_GPX = {200: {"description": "Fichier GPX 1.1", "content": {"application/gpx+xml": {}}}}


@api.get("/routes/{route_id}/gpx", response_class=Response, responses=_GPX)
def api_route_gpx(route_id: int):
    row = _saved_route(route_id)
    feature = row["geojson"]
    if not feature or not feature["geometry"]["coordinates"]:
        raise Refused(404, "route_without_line", "Itinéraire enregistré sans tracé.")
    return _gpx_file(to_gpx(feature, row["name"] or f"Itinéraire {route_id}", row["warnings"]), f"route_{route_id}.gpx")


def _gpx_file(text, filename):
    return Response(content=text, media_type="application/gpx+xml",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@api.post("/export/gpx", response_class=Response, responses=_GPX)
def api_export_gpx(req: out.GpxRequest):
    """GPX d'un itinéraire reçu du serveur, enregistré ou non, même si le calcul a expiré."""
    return _gpx_file(to_gpx(req.route.model_dump(exclude_unset=True), req.name, [w.model_dump() for w in req.warnings], req.stale),
                     "alpineroute.gpx")


# --- Fichiers de la carte ---

@api.get("/map", response_model=out.MapFiles, **_JSON)
def api_map():
    """Fond et relief préparés avec l'édition. Un fichier absent n'est pas cité."""
    return tiles.files()


@api.get("/map/{name}.pmtiles", response_class=FileResponse, responses={
    200: {"description": "Archive PMTiles entière", "content": {"application/vnd.pmtiles": {}}},
    206: {"description": "Morceau demandé par Range", "content": {"application/vnd.pmtiles": {}}}})
def api_map_file(name: str):
    try:
        return tiles.response(name)
    except DataNotFoundError:
        raise Refused(404, "map_not_found", "Fichier de carte absent du serveur.")


# --- Calques (overlays) ---

@api.get("/glaciers", response_model=out.FeatureCollection)
def api_glaciers(bbox: str = Query(..., description="xmin,ymin,xmax,ymax en WGS84")):
    """Retourne les contours glaciaires dans la bbox en GeoJSON."""
    try:
        parts = [float(x) for x in bbox.split(",")]
        lon_min, lat_min, lon_max, lat_max = parts
        if not all(map(math.isfinite, parts)) or lon_max <= lon_min or lat_max <= lat_min:
            raise ValueError
    except ValueError:
        raise Refused(400, "invalid_bbox", "Emprise invalide, attendu : xmin,ymin,xmax,ymax.")
    if max(lon_max - lon_min, lat_max - lat_min) > GLACIER_BBOX_MAX_DEG or not (-90 <= lat_min and lat_max <= 90):
        raise Refused(400, "bbox_too_large", f"Emprise trop grande, {GLACIER_BBOX_MAX_DEG} degrés de côté au plus.")

    try:
        from pyproj import Transformer
        from alpineroute.config import CRS_L93

        # reprojeter bbox WGS84 -> L93
        transformer = Transformer.from_crs("EPSG:4326", CRS_L93, always_xy=True)
        x1, y1 = transformer.transform(lon_min, lat_min)
        x2, y2 = transformer.transform(lon_max, lat_max)
        bbox_l93 = {
            "xmin": min(x1, x2), "ymin": min(y1, y2),
            "xmax": max(x1, x2), "ymax": max(y1, y2),
        }

        try:
            gdf = load_glaciers(bbox_l93)
        except DataNotFoundError:
            return {"type": "FeatureCollection", "features": []}
        if len(gdf) == 0:
            return {"type": "FeatureCollection", "features": []}

        # reprojeter en WGS84 + simplifier pour le front
        gdf = gdf.to_crs(CRS_WGS84)
        gdf["geometry"] = gdf.geometry.simplify(0.0005)  # ~50m

        # garder quelques colonnes utiles
        keep = [c for c in ["source", "date", "nom", "glims_id", "glac_name", "area_km2", "geometry"]
                if c in gdf.columns]
        geojson = json.loads(gdf[keep].to_json())
        return geojson

    except Exception as e:
        logger.warning("glaciers endpoint error: %s", e)
        return JSONResponse(status_code=500, content={"detail": _ERROR_TEXT["glaciers_unavailable"],
                                                      "code": "glaciers_unavailable"})


# Zones CRUD

@api.get("/zones", response_model=out.ZoneList)
async def api_list_zones(
    zone_type: Optional[str] = Query(None),
    active_only: bool = Query(False),
):
    rows = list_zones(DB_PATH, zone_type=zone_type, active_only=active_only)
    return {"zones": rows, "count": len(rows)}


@api.post("/zones", status_code=201, response_model=out.Done)
async def api_create_zone(body: ZoneCreate):
    zone_data = body.model_dump()
    zone_id = save_zone(DB_PATH, zone_data)
    return {"status": "created", "id": zone_id}


@api.get("/zones/{zone_id}", response_model=out.Zone)
async def api_get_zone(zone_id: int):
    row = get_zone(DB_PATH, zone_id)
    if row is None:
        raise Refused(404, "zone_not_found", "Zone introuvable.")
    return row


@api.put("/zones/{zone_id}", response_model=out.Done)
async def api_update_zone(zone_id: int, body: ZoneUpdate):
    updates = body.model_dump(exclude_unset=True)
    if not updates:
        raise Refused(400, "empty_update", "Rien à mettre à jour.")
    ok = update_zone(DB_PATH, zone_id, updates)
    if not ok:
        raise Refused(404, "zone_not_found", "Zone introuvable.")
    return {"status": "updated", "id": zone_id}


@api.delete("/zones/{zone_id}", response_model=out.Done)
async def api_delete_zone(zone_id: int):
    ok = delete_zone(DB_PATH, zone_id)
    if not ok:
        raise Refused(404, "zone_not_found", "Zone introuvable.")
    return {"status": "deleted", "id": zone_id}


# --- Terrain segments ---

@api.get("/terrain-segments", response_model=out.TerrainSegmentList)
async def api_list_terrain_segments(
    segment_type: Optional[str] = Query(None),
):
    rows = list_terrain_segments(DB_PATH, segment_type=segment_type)
    return {"segments": rows, "count": len(rows)}


@api.get("/terrain-segments/geojson", response_model=out.FeatureCollection)
async def api_terrain_segments_geojson(
    segment_type: Optional[str] = Query(None),
):
    fc = get_terrain_segments_geojson(DB_PATH, segment_type=segment_type)
    return fc


@api.get("/library/geojson", response_model=out.FeatureCollection)
async def api_library_geojson():
    return library_geojson(DB_PATH)


# --- Alpine routes (traces GPX indexees) ---

@api.get("/alpine-routes", response_model=out.AlpineRouteList)
async def api_list_alpine_routes(
    massif: Optional[str] = Query(None),
    summit: Optional[str] = Query(None),
):
    rows = list_alpine_routes(DB_PATH, massif=massif, summit=summit)
    return {"routes": rows, "count": len(rows)}


# routes fixes AVANT la parametrique /{route_id}
@api.get("/alpine-routes/summits", response_model=out.SummitList)
async def api_list_summits():
    rows = list_summits(DB_PATH)
    return {"summits": rows, "count": len(rows)}


@api.get("/alpine-routes/geojson", response_model=out.FeatureCollection)
async def api_alpine_routes_geojson(
    massif: Optional[str] = Query(None),
    summit: Optional[str] = Query(None),
):
    fc = get_alpine_routes_geojson(DB_PATH, massif=massif, summit=summit)
    return fc


@api.get("/alpine-routes/{route_id}", response_model=out.AlpineRouteDetail)
async def api_get_alpine_route(route_id: int):
    row = get_alpine_route(DB_PATH, route_id)
    if row is None:
        raise Refused(404, "alpine_route_not_found", "Trace introuvable.")
    return row


@api.get("/alpine-routes/{route_id}/gpx", response_class=FileResponse, responses=_GPX)
async def api_alpine_route_gpx(route_id: int):
    row = get_alpine_route(DB_PATH, route_id)
    if row is None:
        raise Refused(404, "alpine_route_not_found", "Trace introuvable.")
    gpx_path = resolve_gpx(row["gpx_path"])
    if not os.path.isfile(gpx_path):
        logger.warning("fichier gpx introuvable: %s", gpx_path)
        raise Refused(404, "gpx_file_missing", "Fichier GPX introuvable.")
    return FileResponse(
        gpx_path,
        media_type="application/gpx+xml",
        filename=os.path.basename(gpx_path),
    )


# administration : hors de /v1, nginx la ferme de l'exterieur
@app.post("/admin/reload-index", response_model=out.IndexReloaded, responses=_ERRORS)
async def api_reload_index():
    try:
        result = reload_index()
        return {"status": "ok", **result}
    except Exception:
        logger.exception("reload-index error")
        return JSONResponse(status_code=500, content={"detail": _ERROR_TEXT["reload_failed"], "code": "reload_failed"})


# --- Cache admin ---

@app.post("/admin/invalidate-cache", response_model=out.CacheCleared, responses=_ERRORS)
async def api_invalidate_cache(bbox: Optional[dict] = None):
    from alpineroute.cost.cache import invalidate_cache
    bbox_l93 = None
    if bbox:
        bbox_l93 = {
            "xmin": bbox.get("xmin", 0), "ymin": bbox.get("ymin", 0),
            "xmax": bbox.get("xmax", 0), "ymax": bbox.get("ymax", 0),
        }
    n = invalidate_cache(bbox_l93)
    return {"status": "ok", "invalidated": n}


@app.get("/admin/cache-stats", response_model=out.CacheStats)
async def api_cache_stats():
    from alpineroute.cost.cache import cache_stats
    return cache_stats()


# --- montage ---

app.include_router(api, prefix="/v1")


def _openapi():
    """Schema genere, plus le message du flux que fastapi ne voit pas passer."""
    if app.openapi_schema is None:
        schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
        # un pas de version de fastapi ne doit pas changer le fichier
        schema["paths"] = dict(sorted(schema["paths"].items()))
        app.openapi_schema = schema
    return app.openapi_schema


app.openapi = _openapi
