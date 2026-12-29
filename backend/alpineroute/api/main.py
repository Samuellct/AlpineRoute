# API FastAPI -- v2.0 pipeline adaptatif + CRUD routes/zones + GPX
# plus de chargement au startup, chaque requete lance le pipeline complet

import os
import json
import asyncio
import logging
import math
from contextlib import asynccontextmanager
from typing import Optional

import gpxpy
import gpxpy.gpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import StreamingResponse, Response, FileResponse, JSONResponse

from alpineroute.config import (
    DEM_CACHE_DIR, COST_CACHE_DIR, DB_PATH, CORS_ORIGINS, CRS_WGS84,
    JOB_WORKERS, JOB_QUEUE, JOB_TTL_S, DEV_LAYERS, ALLOWED_HOSTS, MAX_BODY_BYTES, GLACIER_BBOX_MAX_DEG,
)
from alpineroute.api.guard import WriteGuard
from alpineroute.api.models import RouteRequest, ZoneCreate, ZoneUpdate
from alpineroute.api.jobs import JobStore, BusyError
from alpineroute.api.layers import render_layer
from alpineroute import geocode
from alpineroute.pipeline import run_pipeline
from alpineroute.stages.context import PROFILE_REASON_TEXT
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


# --- App ---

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
    logger.info("AlpineRoute API v2.0 ready")
    yield
    jobs.clear()
    jobs.shutdown()


app = FastAPI(
    title="AlpineRoute Optimizer",
    version="2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(WriteGuard, origins=CORS_ORIGINS, max_body=MAX_BODY_BYTES)
# en dernier donc devant : un nom de domaine qui pointe sur 127.0.0.1 ne passe pas
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)


# ---- Calculate ----

@app.get("/health")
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


def _error_info(e):
    """exception -> (statut http, code, texte lisible)."""
    code = getattr(e, "code", None)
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


# meme ligne que l'export du front (gpx.ts)
DATA_CREDIT = "Données : contributeurs d'OpenStreetMap (ODbL), IGN, ESA WorldCover, Copernicus GLO-30, RGI 7.0."

# noms des champs pour un refus de saisie
_FIELD_TEXT = {
    "name": "nom", "zone_type": "type de zone", "cost_multiplier": "multiplicateur", "geojson": "contour de la zone",
    "start_lat": "départ", "start_lon": "départ", "end_lat": "arrivée", "end_lon": "arrivée",
    "month": "mois", "n_alternatives": "nombre d'itinéraires", "max_grade": "cotation",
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
@app.get("/geocode")
def api_geocode(q: str = Query(..., min_length=3, max_length=200)):
    try:
        return {"results": geocode.search(q)}
    except DownloadError as e:
        status, code, text = _error_info(e)
        logger.warning("geocode fail: %s", e)
        return JSONResponse(status_code=status, content={"detail": text, "code": code})


def _error_response(e):
    status, code, text = _error_info(e)
    return JSONResponse(status_code=status, content={"detail": text, "code": code})


@app.post("/calculate")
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


# -- SSE async --

def _calc_job(req):
    """Travail d'un job : pipeline, puis calques dev rendus et gardes avec le job."""
    def work(job_id):
        def _progress_cb(pct, step):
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


@app.post("/calculate-async")
async def calculate_async(req: RouteRequest):
    try:
        job_id = jobs.submit(_calc_job(req))
    except BusyError as e:
        logger.info("calcul refuse: file pleine (%d)", jobs.active)
        return _error_response(e)
    return {"job_id": job_id}


@app.get("/progress/{job_id}")
async def progress_sse(job_id: str):
    async def gen():
        last_pct = -1
        last_status = ""
        while True:
            job = jobs.get(job_id)
            if job is None:
                yield f"event: error\ndata: {json.dumps({'error': 'job not found'})}\n\n"
                break
            pct = job["progress"]
            status = job["status"]
            # envoyer si progress OU status a change
            if pct != last_pct or status != last_status:
                payload = {
                    "progress": pct, "step": job["step"],
                    "message": job["message"], "status": status,
                }
                if status == "completed" and "result" in job:
                    payload["result"] = job["result"]
                if status == "error":
                    payload["code"] = job.get("code", "internal_error")
                yield f"data: {json.dumps(payload)}\n\n"
                last_pct = pct
                last_status = status
                if status in ("completed", "error"):
                    break
            await asyncio.sleep(0.2)

    return StreamingResponse(
        gen(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- Calques dev du job (cout, altitude), ALPINEROUTE_DEV_LAYERS=1 ---

@app.get("/jobs/{job_id}/layers/{kind}")
async def api_job_layer(job_id: str, kind: str):
    job = jobs.get(job_id) if DEV_LAYERS else None
    layer = (job or {}).get("layers", {}).get(kind)
    if layer is None:
        raise HTTPException(404, "calque indisponible pour ce calcul")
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

@app.get("/routes")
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


@app.get("/routes/{route_id}")
async def api_get_route(route_id: int):
    row = get_route(DB_PATH, route_id)
    if row is None:
        raise HTTPException(404, f"route {route_id} not found")
    # parse le geojson stocke
    if row.get("geojson") and isinstance(row["geojson"], str):
        try:
            row["geojson"] = json.loads(row["geojson"])
        except json.JSONDecodeError:
            pass
    return row


@app.delete("/routes/{route_id}")
async def api_delete_route(route_id: int):
    ok = delete_route(DB_PATH, route_id)
    if not ok:
        raise HTTPException(404, f"route {route_id} not found")
    return {"status": "deleted", "id": route_id}


@app.get("/routes/{route_id}/gpx")
async def api_route_gpx(route_id: int):
    row = get_route(DB_PATH, route_id)
    if row is None:
        raise HTTPException(404, f"route {route_id} not found")

    geojson_str = row.get("geojson")
    if not geojson_str:
        raise HTTPException(404, "pas de geojson pour cette route")

    if isinstance(geojson_str, str):
        geojson_data = json.loads(geojson_str)
    else:
        geojson_data = geojson_str

    # extraire les coordonnees du Feature
    coords = geojson_data.get("geometry", {}).get("coordinates", [])
    if not coords:
        raise HTTPException(404, "GeoJSON sans coordonnées")

    # construire le GPX en memoire
    gpx = gpxpy.gpx.GPX()
    route_name = row.get("name") or f"Route #{route_id}"
    reasons = [PROFILE_REASON_TEXT.get(v["reason"], v["reason"])
               for v in geojson_data.get("properties", {}).get("out_of_profile") or []]
    if reasons:
        route_name = f"HORS PROFIL - {route_name}"
    gpx.name = route_name
    gpx.creator = "AlpineRoute Optimizer"

    dist_km = (row.get("distance_m") or 0) / 1000
    # les itineraires d'avant la fourchette n'ont que la duree de Tobler
    dur = geojson_data.get("properties", {}).get("duration")
    span = f"{dur['p25_h']:.1f}-{dur['p75_h']:.1f}h" if dur else f"~{row.get('time_tobler_h', 0):.1f}h"
    # ce qui concerne une autre trace que celle-ci n'a rien a faire dans le fichier
    notes = [w["message"] for w in row["warnings"] if w["code"] not in ("out_of_profile_alternative", "no_route_in_profile")]
    head = [f"HORS PROFIL : {', '.join(reasons)}."] if reasons else []
    gpx.description = "\n".join(head + [f"Route {dist_km:.1f}km D+{row.get('dplus_m') or 0:.0f}m {span}"] + notes)

    gpx.description += f"\n{DATA_CREDIT}"
    gpx.copyright_author = DATA_CREDIT
    gpx.copyright_license = "https://opendatacommons.org/licenses/odbl/1-0/"

    track = gpxpy.gpx.GPXTrack()
    track.name = route_name
    track.description = gpx.description
    gpx.tracks.append(track)

    segment = gpxpy.gpx.GPXTrackSegment()
    track.segments.append(segment)

    for pt in coords:
        lon, lat = pt[0], pt[1]
        elev = pt[2] if len(pt) > 2 else None
        segment.points.append(
            gpxpy.gpx.GPXTrackPoint(latitude=lat, longitude=lon, elevation=elev)
        )

    xml = gpx.to_xml()
    filename = f"route_{route_id}.gpx"

    return Response(
        content=xml,
        media_type="application/gpx+xml",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# --- Calques (overlays) ---

@app.get("/glaciers")
def api_glaciers(bbox: str = Query(..., description="xmin,ymin,xmax,ymax en WGS84")):
    """Retourne les contours glaciaires dans la bbox en GeoJSON."""
    try:
        parts = [float(x) for x in bbox.split(",")]
        lon_min, lat_min, lon_max, lat_max = parts
        if not all(map(math.isfinite, parts)) or lon_max <= lon_min or lat_max <= lat_min:
            raise ValueError
    except ValueError:
        raise HTTPException(400, "bbox invalide, format: xmin,ymin,xmax,ymax")
    if max(lon_max - lon_min, lat_max - lat_min) > GLACIER_BBOX_MAX_DEG or not (-90 <= lat_min and lat_max <= 90):
        raise HTTPException(400, f"bbox trop grande, {GLACIER_BBOX_MAX_DEG} degrés de côté au plus")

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

    except HTTPException:
        raise
    except Exception as e:
        logger.warning("glaciers endpoint error: %s", e)
        return JSONResponse(status_code=500, content={"detail": _ERROR_TEXT["glaciers_unavailable"],
                                                      "code": "glaciers_unavailable"})


# Zones CRUD

@app.get("/zones")
async def api_list_zones(
    zone_type: Optional[str] = Query(None),
    active_only: bool = Query(False),
):
    rows = list_zones(DB_PATH, zone_type=zone_type, active_only=active_only)
    return {"zones": rows, "count": len(rows)}


@app.post("/zones", status_code=201)
async def api_create_zone(body: ZoneCreate):
    zone_data = body.model_dump()
    zone_id = save_zone(DB_PATH, zone_data)
    return {"status": "created", "id": zone_id}


@app.get("/zones/{zone_id}")
async def api_get_zone(zone_id: int):
    row = get_zone(DB_PATH, zone_id)
    if row is None:
        raise HTTPException(404, f"zone {zone_id} not found")
    return row


@app.put("/zones/{zone_id}")
async def api_update_zone(zone_id: int, body: ZoneUpdate):
    updates = body.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(400, "rien à mettre à jour")
    ok = update_zone(DB_PATH, zone_id, updates)
    if not ok:
        raise HTTPException(404, f"zone {zone_id} not found")
    return {"status": "updated", "id": zone_id}


@app.delete("/zones/{zone_id}")
async def api_delete_zone(zone_id: int):
    ok = delete_zone(DB_PATH, zone_id)
    if not ok:
        raise HTTPException(404, f"zone {zone_id} not found")
    return {"status": "deleted", "id": zone_id}


# --- Terrain segments ---

@app.get("/terrain-segments")
async def api_list_terrain_segments(
    segment_type: Optional[str] = Query(None),
):
    rows = list_terrain_segments(DB_PATH, segment_type=segment_type)
    return {"segments": rows, "count": len(rows)}


@app.get("/terrain-segments/geojson")
async def api_terrain_segments_geojson(
    segment_type: Optional[str] = Query(None),
):
    fc = get_terrain_segments_geojson(DB_PATH, segment_type=segment_type)
    return fc


# --- Alpine routes (traces GPX indexees) ---

@app.get("/alpine-routes")
async def api_list_alpine_routes(
    massif: Optional[str] = Query(None),
    summit: Optional[str] = Query(None),
):
    rows = list_alpine_routes(DB_PATH, massif=massif, summit=summit)
    return {"routes": rows, "count": len(rows)}


# routes fixes AVANT la parametrique /{route_id}
@app.get("/alpine-routes/summits")
async def api_list_summits():
    rows = list_summits(DB_PATH)
    return {"summits": rows, "count": len(rows)}


@app.get("/alpine-routes/geojson")
async def api_alpine_routes_geojson(
    massif: Optional[str] = Query(None),
    summit: Optional[str] = Query(None),
):
    fc = get_alpine_routes_geojson(DB_PATH, massif=massif, summit=summit)
    return fc


@app.get("/alpine-routes/{route_id}")
async def api_get_alpine_route(route_id: int):
    row = get_alpine_route(DB_PATH, route_id)
    if row is None:
        raise HTTPException(404, f"alpine route {route_id} not found")
    return row


@app.get("/alpine-routes/{route_id}/gpx")
async def api_alpine_route_gpx(route_id: int):
    row = get_alpine_route(DB_PATH, route_id)
    if row is None:
        raise HTTPException(404, f"alpine route {route_id} not found")
    gpx_path = resolve_gpx(row["gpx_path"])
    if not os.path.isfile(gpx_path):
        logger.warning("fichier gpx introuvable: %s", gpx_path)
        raise HTTPException(404, "fichier GPX introuvable")
    return FileResponse(
        gpx_path,
        media_type="application/gpx+xml",
        filename=os.path.basename(gpx_path),
    )


@app.post("/admin/reload-index")
async def api_reload_index():
    try:
        result = reload_index()
        return {"status": "ok", **result}
    except Exception:
        logger.exception("reload-index error")
        return JSONResponse(status_code=500, content={"detail": _ERROR_TEXT["reload_failed"], "code": "reload_failed"})


# --- Cache admin ---

@app.post("/admin/invalidate-cache")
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


@app.get("/admin/cache-stats")
async def api_cache_stats():
    from alpineroute.cost.cache import cache_stats
    return cache_stats()
