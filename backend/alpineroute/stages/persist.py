# etage 6 : sauvegarde

import json
import logging
import sqlite3

from alpineroute.config import DB_PATH, FINE_RESOLUTIONS
from alpineroute.db.crud import save_route

logger = logging.getLogger(__name__)


def persist(ctx, result):
    """Etage 6 : enregistre l'itineraire principal ; un echec devient un avertissement."""
    req = ctx.req
    route = result.get("route")
    if not req.save or result.get("status") != "ok" or not route:
        return
    props = route["properties"]
    route_data = {
        "name": req.name,
        "start_lat": req.start_lat, "start_lon": req.start_lon,
        "end_lat": req.end_lat, "end_lon": req.end_lon,
        "resolution": ctx.resolution or FINE_RESOLUTIONS[0], "month": req.month,
        "acclimatized": req.acclimatized,
        "distance_m": props["distance_km"] * 1000,
        "dplus_m": props["dplus_m"], "dminus_m": props["dminus_m"],
        "time_tobler_h": props["time_tobler_h"],
        "glacier_pct": props.get("glacier_pct", 0),
        "cost_total": props.get("cost_total"),
        "computation_time_s": result.get("computation_time_s", 0),
        "geojson": json.dumps(route),
        "warnings": ctx.warnings,
    }
    try:
        result["saved_route_id"] = save_route(DB_PATH, route_data)
    except (sqlite3.Error, OSError) as e:
        # save fail = pas bloquant, mais on le dit
        logger.warning("auto-save failed: %s", e)
        ctx.warnings.append({"code": "save_failed",
                             "message": "Itinéraire calculé mais non enregistré."})
