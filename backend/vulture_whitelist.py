# faux positifs de vulture (confiance 60) : utilises par un framework, pas par un appel direct
# vulture alpineroute scripts bench vulture_whitelist.py --min-confidence 60
# ruff: noqa
from alpineroute.api import main, models

# endpoints FastAPI, enregistres par decorateur
main.health
main.api_geocode
main.calculate
main.calculate_async
main.progress_sse
main.api_job_layer
main.api_list_routes
main.api_get_route
main.api_delete_route
main.api_route_gpx
main.api_glaciers
main.api_list_zones
main.api_create_zone
main.api_get_zone
main.api_update_zone
main.api_delete_zone
main.api_list_terrain_segments
main.api_terrain_segments_geojson
main.api_list_alpine_routes
main.api_list_summits
main.api_alpine_routes_geojson
main.api_get_alpine_route
main.api_alpine_route_gpx
main.api_reload_index
main.api_invalidate_cache
main.api_cache_stats
main._validation_error

# champs et validateurs pydantic (cls impose par field_validator)
models.HikerProfile.max_grade
models.HikerProfile.check_grade
models.RouteRequest.check_lat
models.RouteRequest.anisotropic     # ignore, garde pour les anciens clients
models.RouteRequest.check_lon
models.RouteRequest.check_resolution
models.RouteRequest.check_month
models.RouteRequest.check_n_alternatives
models.ZoneCreate.cost_multiplier
models.ZoneCreate.check_zone_type
models.ZoneUpdate.cost_multiplier
models.ZoneUpdate.check_zone_type
cls

# attributs poses sur des objets de bibliotheques
row_factory     # sqlite3.Connection
creator         # gpxpy.GPX
copyright_author
copyright_license
dirs            # deballage de os.walk

# utilises par les tests seulement (remise a zero, lecture de l'etat)
from alpineroute import geocode
from alpineroute.routing import gpx_graph, valhalla_client
geocode.clear_cache
gpx_graph.current_network
valhalla_client.reset_state
