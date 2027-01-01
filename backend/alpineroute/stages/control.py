# dernier controle avant l'affichage, resume et avertissements propres a un trace

import logging

from alpineroute.config import SNOW_LIKELY_ABOVE_M, STEEP_DEG, UNGRADED_STEEP_DEG, UNGRADED_WARN_KM
from alpineroute.cost.zones import is_forbidden, zone_area
from alpineroute.routing import check
from alpineroute.routing.gpx_graph import current_network
from alpineroute.routing.profile import MAX_GRADE
from alpineroute.routing.summary import summarize
from alpineroute.stages.context import _forbidden, _fr, _reasons_text, _user_zones

logger = logging.getLogger(__name__)


def _flag_alternatives(ctx, features):
    reasons = sorted({v["reason"] for f in features for v in f["properties"]["out_of_profile"]})
    ctx.warnings.append({"code": "out_of_profile_alternative",
                         "message": "Alternative hors profil : " + _reasons_text(reasons) + ".", "reasons": reasons})


def _mark_drawn(feature):
    net = current_network()
    spans = check.drawn_spans(feature, net and net.drawn)
    if spans:
        feature["properties"].update(drawn_spans=spans, drawn_km=round(sum(b - a for a, b in spans), 2))


def _measure(ctx, features):
    """Chaque trace relu contre le profil, les zones, le relief a 30 m et les espaces proteges.
    -> pour chacun, faux si les contours glaciaires manquent"""
    clear = check.around([ctx.start, ctx.end])
    forbidden = _forbidden(ctx)
    known = [check.control(f, ctx.profile, clear, forbidden) for f in features]
    for f in features:
        check.too_steep(f, ctx.profile)
    try:
        for f in features:
            check.off_trail_limits(f, ctx.profile, ctx.coarse_outside)
    except Exception as e:
        logger.warning("controle des espaces proteges impossible: %s", e)
        ctx.degrade("protected")
    return known


def fits(ctx, feature):
    """Le trace fini tient-il dans le profil ? A demander avant de comparer deux candidats."""
    _measure(ctx, [feature])
    return not feature["properties"].get("out_of_profile")


def _control(ctx, result):
    """Dernier mot avant l'affichage : ce qui sort du profil n'est jamais l'itineraire principal."""
    routes = result.get("routes") or [result["route"]]
    known = _measure(ctx, routes)
    for f in routes:
        _mark_drawn(f)
        check.drop_tunnels(f)
    if not all(known) and not any(w["code"] == "profile_check_incomplete" and "glacier" in w["reasons"]
                                  for w in ctx.warnings):
        ctx.degrade("glacier")
    good = [f for f in routes if not f["properties"].get("out_of_profile")]
    bad = [f for f in routes if f["properties"].get("out_of_profile")]
    if result.get("route") is not None and bad:
        ctx.warnings = [w for w in ctx.warnings if w["code"] != "out_of_profile_alternative"]
        if good:
            _flag_alternatives(ctx, bad)
        else:
            reasons = [v["reason"] for v in bad[0]["properties"]["out_of_profile"]]
            ctx.fallback(result.get("strategy"), "out_of_profile", "control")
            ctx.warnings.append({"code": "no_route_in_profile", "reasons": reasons,
                                 "message": "Aucun itinéraire dans ton profil. Itinéraire hors profil : "
                                            + _reasons_text(reasons) + "."})
            result.update(status="out_of_profile")
        routes = good + bad
        result.update(route=good[0] if good else None, routes=routes, n_routes=len(routes))
    if result["status"] == "out_of_profile":
        # motifs relus apres le controle : une zone ou un glacier a pu s'y ajouter
        reasons = [v["reason"] for v in routes[0]["properties"].get("out_of_profile") or []]
        for w in ctx.warnings:
            if w["code"] == "no_route_in_profile" and reasons:
                w["message"] = w["message"].split(" : ")[0] + " : " + _reasons_text(reasons) + "."
                w["reasons"] = reasons
    return result


# --- avertissements propres a un trace ---

def _told(km):
    return f"{1000 * km:.0f} m" if km < 1 else f"{_fr(km)} km"


_ZONE_TEXT = {"crevasse": "crevasse", "serac": "sérac", "cornice": "corniche", "rockfall": "chute de pierres"}

_MONTHS = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
           "novembre", "décembre")


def _steep_text(ctx, feature):
    found = feature["properties"].get("steep_passages")
    if not found:
        return None
    lengths = [x["length_m"] for x in found]
    return (f"Pente de plus de {STEEP_DEG}° : {sum(lengths)} m au total, {max(lengths)} m d'affilée, "
            f"{max(x['max_deg'] for x in found)}° au plus raide.")


def _too_steep_text(ctx, feature):
    found = feature["properties"].get("too_steep")
    if not found:
        return None
    return f"Hors sentier plus raide que ton profil sur {found['length_m']} m, {found['max_deg']}° au plus raide."


def _ungraded_text(ctx, feature):
    km = feature["properties"].get("ungraded_km") or 0
    if km < UNGRADED_WARN_KM:
        return None
    steep = 0
    if (ctx.max_diff or MAX_GRADE) <= 2 and getattr(ctx.profile, "activity", "hiking") == "hiking":
        steep = check.ungraded_steep_m(feature)
    return f"{_fr(km)} km sans cotation connue" + (
        f", dont {steep:.0f} m sur un versant de plus de {UNGRADED_STEEP_DEG}°." if steep else ".")


def _zones_text(ctx, feature):
    """Zones de danger traversees ; une zone interdite passe par les motifs hors profil."""
    found = []
    for z in _user_zones(ctx):
        m = 0 if is_forbidden(z) else check.crossed_m(feature, zone_area([z]))
        if m >= 1:
            kind = _ZONE_TEXT.get(z["zone_type"])
            found.append(f"{z['name']}{f' ({kind})' if kind else ''} sur {m:.0f} m")
    return "Passe dans tes zones : " + " ; ".join(found) + "." if found else None


def _snow_text(ctx, feature):
    month = ctx.req.month
    found = [s for s in feature["properties"].get("segments") or [] if s["snow_likely"]]
    if not found:
        return None
    km = sum(s["length_m"] for s in found) / 1000
    return (f"Neige probable en {_MONTHS[month - 1]} dès {SNOW_LIKELY_ABOVE_M[month]} m, sur {_told(km)} du tracé. "
            "Le calcul suppose un terrain sec.")


def _glacier_text(ctx, feature):
    km, years = feature["properties"].get("glacier_km"), feature["properties"].get("glacier_years")
    if not km:
        return None
    when = "sans date" if not years else f"de {years[0]}" if years[0] == years[1] else f"de {years[0]} à {years[1]}"
    return f"Glacier sur {_fr(km)} km, contours {when}. Crevasses non connues."


def _flat_text(ctx, feature):
    km = feature["properties"].get("flat_km")
    return f"Altitude inconnue sur {_fr(km)} km : durée et dénivelé sous-estimés." if km else None


def _drawn_text(ctx, feature):
    km = feature["properties"].get("drawn_km")
    return f"Trace dessinée sur {_fr(km)} km, non relevée sur le terrain." if km else None


def _coarse_text(ctx, feature):
    km = feature["properties"].get("coarse_km")
    if not km:
        return None
    off = feature["properties"].get("unverified_km")
    return f"Relief à 30 m sur {_fr(km)} km, moins précis" + (
        f", dont {1000 * off:.0f} m hors sentier à la pente non vérifiée." if off else ".")


def _protected_text(ctx, feature):
    found = []
    for a in feature["properties"].get("protected_areas") or []:
        rule = ("sentiers demandés par le gestionnaire" if a["rule"] == "advice" else
                "hors sentier réservé à l'alpinisme")
        found.append(f"{a['name']} sur {1000 * a['km']:.0f} m, {rule} ({a['act']})")
    return "Hors sentier en espace protégé : " + " ; ".join(found) + "." if found else None


_ROUTE_WARNINGS = (("coarse_relief", _coarse_text), ("protected_area", _protected_text), ("elevation_unknown", _flat_text), ("drawn_trace", _drawn_text), ("glacier", _glacier_text), ("beyond_profile", _too_steep_text), ("steep_passages", _steep_text), ("ungraded_trail", _ungraded_text), ("user_zone", _zones_text),
                   ("snow_possible", _snow_text))


def _route_warnings(ctx, result):
    """Chaque itineraire porte les siens (l'export en a besoin), la reponse montre ceux du premier."""
    routes = [f for f in result.get("routes") or [result.get("route")] if f]
    for f in routes:
        found = [(code, text(ctx, f)) for code, text in _ROUTE_WARNINGS]
        f["properties"]["warnings"] = [{"code": c, "message": m} for c, m in found if m]
    if routes:
        ctx.warnings.extend(routes[0]["properties"]["warnings"])


def _summarize(ctx, result):
    """Denivele, duree et soleil de chaque itineraire, meme calcul quelle que soit la branche."""
    routes = result.get("routes") or [result.get("route")]
    try:
        summarize(routes, ctx.req.month, getattr(ctx.profile, "activity", "hiking"), ctx.req.acclimatized)
    except Exception as e:
        logger.warning("resume de l'itineraire incomplet: %s", e, exc_info=True)
        ctx.degrade("summary")
