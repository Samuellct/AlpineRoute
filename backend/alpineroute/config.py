# config centralisee -- tous les params du pipeline

import math
import os

# ---- chemins de base ----
# en dev: relatif au repo. En prod/docker: surcharge via env vars
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("ALPINEROUTE_DATA_DIR", os.path.join(BASE_DIR, "data"))  # base sqlite, gpx, osm, rgi
# caches lourds (MNT, cout, radiation, osm) : a part pr pouvoir les mettre sur un autre disque
CACHE_DIR = os.environ.get("ALPINEROUTE_CACHE_DIR", os.path.join(DATA_DIR, "cache"))
DEM_CACHE_DIR = os.path.join(CACHE_DIR, "dem")       # dalles MNT telecharges
COST_CACHE_DIR = os.path.join(CACHE_DIR, "cost")     # surfaces de cout serialisees npz
COST_CACHE_MAX_AGE_DAYS = 90    # TTL cache en jours
# plafond disque du cache de cout (Mo), eviction LRU au-dela ; 171 a 437 Mo par grosse entree
COST_CACHE_MAX_MB = int(os.environ.get("ALPINEROUTE_COST_CACHE_MAX_MB", "5000"))
COST_CACHE_VERSION = "2.6.0"    # bump pour invalider les anciens caches
# donnees preparees sur le PC et datees (cf backend/scripts/build_*.py), lecture seule
EDITION_DIR = os.environ.get("ALPINEROUTE_EDITION_DIR", os.path.join(DATA_DIR, "edition"))
RGI_DIR = os.path.join(DATA_DIR, "rgi")         # shapefiles glaciers RGI 7.0
DB_PATH = os.environ.get("ALPINEROUTE_DB_PATH", os.path.join(DATA_DIR, "alpineroute.db"))  # sqlite
GPX_DIR = os.path.join(DATA_DIR, "gpx")          # traces GPX importees
GPX_INDEX_PATH = os.path.join(GPX_DIR, "index.json")  # index des traces

# graphe GPX overlay (Phase 11)
GPX_SUBSAMPLE_M = 10          # sous-echantillonnage (avant 50, coupait les virages)
GPX_MERGE_TOLERANCE_M = 12    # fusion noeuds proches inter-traces (avant 30, ecrasait les lacets)
GPX_PORTAL_SNAP_M = 350       # max dist snap pour portal Valhalla
GPX_CORRIDOR_RATIO = 0.50     # largeur corridor = 50% de la dist start-end
GPX_CORRIDOR_MIN_M = 4000     # corridor minimum 4km
GPX_ROUTE_TRAIL_COST = 0.30   # trail_cost fixe pour les traces "route"

# ---- CRS ----
CRS_L93 = "EPSG:2154"    # Lambert-93, projection officielle France
CRS_WGS84 = "EPSG:4326"  # GPS classique (lat/lon)

# ---- resolution lidar par defaut ----

# ---- nodata ----
NODATA_VALUE = -9999.0    # sentinel pour les px sans donnees

# ---- IGN WFS/WMS-R ----
WFS_URL = "https://data.geopf.fr/wfs/ows"        # Geoplateforme, ex wxs.ign.fr
WFS_TYPENAME = "IGNF_LIDAR-HD_METADONNEE:metadata"  # 1 polygone / dalle 1 km, liens url_mnt (la couche dalle a disparu fin 2026)
HTTP_TIMEOUT = 60       # timeout requetes WFS/download (sec)
MAX_RETRIES = 3         # nb retries sur erreur reseau
RETRY_DELAY = 2.0       # delai entre retries (sec)

# ---- Copernicus GLO-30 (fallback hors France) ----
COPERNICUS_S3_BASE = "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com"  # S3 public
COPERNICUS_DL_TIMEOUT = 120   # timeout download (sec)

# ---- bbox dynamique ----
BBOX_MARGIN_M = 4000       # marge autour des pts depart/arrivee, si rien n'est precise
BBOX_MAX_SIZE_M = 30000    # max 30km x 30km
BBOX_ALIGN_M = 1000        # aligner sur les dalles IGN (1km)

# ---- duree affichee (Tobler 1993) ----
TOBLER_BASE_SPEED_KMH = 6.0    # vitesse max, en legere descente
TOBLER_OPTIMAL_GRADIENT = 0.05  # pente de cette vitesse max (~3 deg de descente)

# ---- allure du calcul (Wood et al. 2023, PLOS ONE, tab. 2) ----
# v = exp(1.58 + b * versant + c * marche + d * marche^2), pentes en deg, marche > 0 en montee
# durees reelles / calculees sur les traces du massif : 0,99 sur sentier (Tobler 0,85)
FLAT_SPEED_KMH = math.exp(1.58)      # 4,85 km/h
WALK_SLOPE = 0.00965                 # -c
WALK_SLOPE_SQ = 0.00187              # -d
# au-dela, Wood s'effondre (5 fois trop lent a 40 deg) alors que la vitesse verticale reelle se
# maintient : 600 a 830 m/h de mediane entre 20 et 50 deg, montee et descente, traces du massif
STEEP_WALK_DEG = 20
VERTICAL_SPEED_MH = 600

# ---- pente ----
SLOPE_SMOOTH_M = 2.0            # sigma du lissage du MNT avant la pente (m)

# ---- pente et profil, hors sentier (choix d'auteur, aucune source ne fixe ces seuils) ----
SLOPE_LIMIT_DEG = {1: 30, 2: 30, 3: 30, 4: 40, 5: 45, 6: 45}   # par cotation max du profil
STEEP_DEG = 45                  # passage signale, et limite de la marche sans escalade (STRIDE)
CLIMB_LIMIT_DEG = 60            # randonnee avec escalade : ressauts entre STEEP_DEG et ici
ALPINE_FREE_DEG = 55            # alpinisme (crampons, piolets, corde) : libre jusque la
ALPINE_LIMIT_DEG = 75           # alpinisme : ressauts jusque la, mur au-dela
CLIMB_STEP_M = 40               # epaisseur max d'un ressaut
STEEP_GAP_M = 5                 # passages plus proches que ca : un seul
ENDPOINT_CLEAR_M = 30           # rien n'est ferme si pres du depart et de l'arrivee

# ---- glacier ----
# choix d'auteur : evite s'il existe un passage hors glacier au plus 2 fois plus long en temps
GLACIER_AVOIDANCE = 2.0

# ---- cost function : rugosite ----
ROUGHNESS_RADIUS_M = 2.0            # voisinage de l'asperite (STRIDE, Campbell et al. 2024)
# allure x (1 + 1.5 * rugosite en m), cale sur 457 troncons reels hors sentier (0 a 9 a 80 %)
# le 16.5 publie donne ici des durees deux fois trop longues
ROUGHNESS_PER_M = 1.5

# ---- versant : ralentit meme en traversee (Wood, meme tableau, -b) ----
HILLSLOPE_OFF_TRAIL = 0.00731       # allure x exp(k * pente du versant en deg)
HILLSLOPE_ON_TRAIL = 0.00389

# ---- radiation solaire ----
RADIATION_CACHE_DIR = os.path.join(CACHE_DIR, "radiation")  # horizons + radiation mensuelle npz
# plafond disque (Mo), eviction LRU au-dela ; un horizon pese 0,4 a 0,6 Go a 5 m
RADIATION_CACHE_MAX_MB = int(os.environ.get("ALPINEROUTE_RADIATION_CACHE_MAX_MB", "5000"))
RADIATION_N_AZIMUTHS = 36           # 36 directions = 10 deg par pas
RADIATION_THREADS = 2               # fils pour les horizons, par calcul
RADIATION_DEM_RESOLUTION = 5.0      # resolution reduite pour les horizons
RADIATION_TIME_STEP_H = 0.5         # pas de temps integration journaliere (30 min)
RADIATION_HORIZON_MAX_DIST_M = 5000  # portee max calcul ombres (m)
RADIATION_SUMMER_PENALTY = 0.5      # penalite max face exposee en ete
RADIATION_WINTER_PENALTY = 0.3      # penalite max face ombree en hiver
RADIATION_SUMMER_MONTHS = [6, 7, 8, 9]  # mois ou le soleil penalise (sinon c'est l'ombre)
RADIATION_SLOPE_THRESHOLD = 15      # pas de penalite radiation sous ce seuil (deg)
RADIATION_ALTITUDE_THRESHOLD = 2000 # pas de penalite radiation sous cette altitude (m)

# ---- cost function : occupation du sol ----
# entre 1 et 2, rien ne fait mur (les lacs passent par les obstacles). Pas calibre
# TODO: a caler sur des traces horodatees
LANDCOVER_MULTIPLIERS = {
    "unknown": 1.0,
    "grass": 1.0,
    "mineral": 1.0,        # la rugosite du MNT le compte deja
    "shrub": 1.6,
    "open_forest": 1.6,
    "forest": 2.0,
    "building": 2.0,       # franchissable : un refuge peut etre l'arrivee
    "lake": 2.0,           # hors edition seulement, sinon obstacle
}
WORLDCOVER_URL_PATTERN = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"  # S3 public ESA

# ---- OSM / sentiers & barrieres ----
# vitesse relative au plat et preference, provisoires (choix d'auteur, pas de mesure par classe)
TRAIL_SPEED = {
    "paved": 1.0,
    "gravel": 1.0,
    "road": 1.0,
    "trail_t1t2": 1.0,
    "trail_default": 1.0,
    "track_soft": 1.0,
    "trail_t3": 0.97,
    "trail_t4": 0.95,
    "trail_t5": 0.92,
    "trail_t6": 0.9,
}
TRAIL_PREFERENCE = 0.85          # entre 0,5 et 1 : un sentier vaut un detour, pas des km
TRAIL_COST_RANGE = (0.5, 0.95)   # bornes, y compris pour les segments enregistres
TRAIL_COST_MULTIPLIERS = {k: TRAIL_PREFERENCE / v for k, v in TRAIL_SPEED.items()}

TRAIL_BUFFER_M = {               # largeur rasterisation sentier (m)
    "road": 3.0,
    "trail": 3.0,            # avant 1.5, trop etroit a 1m (3px -> decrochages)
    "alpine": 5.0,           # avant 3.0, elargir pour garder le pathfinder colle
}

# graphe local OSM (fallback quand Valhalla ne couvre pas la zone)
TRAIL_GRAPH_SUBSAMPLE_M = 8         # sous-echantillonnage (dense pour garder les lacets)
TRAIL_GRAPH_MERGE_M = 5             # fusion noeuds (conservateur pour eviter les raccourcis)
TRAIL_GRAPH_MAX_SNAP_M = 300        # snap max start/end sur le graphe

RIVER_BUFFER_M = 5.0              # largeur rasterisation barrieres (m)
CANAL_BUFFER_M = 3.0              # canaux
STREAM_BUFFER_M = 2.0             # torrents (penalite, pas barriere)
BRIDGE_BUFFER_M = 3.0             # ponts = ouvertures dans les barrieres
MOTORWAY_BUFFER_M = 5.0           # autoroutes infranchissables
CLIFF_BUFFER_M = 2.0              # falaises OSM, ouvertes la ou passe un sentier
STREAM_CROSSING_PENALTY = 2.0     # penalite traversee torrent hors pont (avant 6, detours de plusieurs km)

# ---- Valhalla (routage reseau) ----
VALHALLA_BASE_URL = os.environ.get("ALPINEROUTE_VALHALLA_URL", "http://localhost:8002")  # conteneur Docker
VALHALLA_TIMEOUT_S = 30           # timeout appel /route (sec)
VALHALLA_RETRY_DELAYS_S = (1, 2, 4, 6)   # reprise sur coupure : 13 s en tout, un redemarrage passe
VALHALLA_STATE_TTL_S = 30         # duree de vie du dernier etat connu (up / down)
VALHALLA_MAX_HIKING_DIFFICULTY = 4   # echelle 1-6 = T1-T6 (sac_scale osm) ; defaut si pas de profil, avant 6 = T6 ouvert sans le dire
PROFILE_MAX_EXCLUDE_LOCATIONS = 50   # limite valhalla par defaut (service_limits.max_exclude_locations)
PROFILE_MAX_REROUTES = 3             # tours d'exclusion des troncons hors profil
VIA_FERRATA_IDS_PATH = os.path.join(DATA_DIR, "osm", "via_ferrata_ids.json")  # repli si pas d'edition
VALHALLA_ELEVATION_INTERVAL_M = 30  # pas d'echantillonnage altitude le long de la route (m)
VALHALLA_DETOUR_THRESHOLD = 3.0   # ratio dist_valhalla / vol_oiseau
# TODO: P02 (lacets, 3,65) part en raster a tort ; un seuil en durees vs ligne droite casse
# 4 couples du banc, a reprendre en comparant a une vraie duree raster
VALHALLA_MIN_DIRECT_M = 500       # en dessous, pas de test detour

# ponts raster (Phase 7) -- comble les gaps OSM courts
BRIDGE_MAX_DISTANCE_M = 300       # dist max directe pour tenter un pont
BRIDGE_DETOUR_RATIO = 2.5         # ratio leg/direct pour detecter un detour
BRIDGE_BBOX_MARGIN_M = 200        # marge autour du pont pour le pathfinding local

# verification snap Valhalla -- dist max entre point demande et snap reseau
SNAP_MAX_DISTANCE_M = 500
GHOST_ROUTE_MIN_DISTANCE_KM = 1.0   # en dessous, route fantome detectee
HYBRID_BBOX_MARGIN_M = 4000         # marge pour chercher des sentiers autour d'une sortie de trace

# bbox couverture PBF Alps (WGS84) -- west, south, east, north
# couvre l'arc alpin FR/IT/CH/AT/SI/DE, a ajuster si changement de PBF
VALHALLA_COVERAGE_BBOX = (4.0, 43.0, 17.5, 49.0)

# ---- API ----
CORS_ORIGINS = os.environ.get("ALPINEROUTE_CORS_ORIGINS", "*").split(",")  # origins autorises
# file de calcul : W en parallele, Q en attente, 429 au-dela (mesure : 2 workers pr 2 vCPU)
JOB_WORKERS = int(os.environ.get("ALPINEROUTE_JOB_WORKERS", "2"))  # calculs en parallele
JOB_QUEUE = int(os.environ.get("ALPINEROUTE_JOB_QUEUE", "4"))  # en attente au-dela des workers
JOB_TTL_S = int(os.environ.get("ALPINEROUTE_JOB_TTL_S", "900"))  # job fini purge apres 15 min
# calques cout et altitude du calcul, mode dev seulement
DEV_LAYERS = os.environ.get("ALPINEROUTE_DEV_LAYERS", "0") == "1"

# ---- validation inputs ----
VALID_LAT_RANGE = (41.0, 50.0)    # France + Alpes + Pyrenees + Benelux
VALID_LON_RANGE = (-2.0, 18.0)    # Atlantique -> Alpes orientales
VALID_RESOLUTIONS = (0.5, 1.0, 2.0, 5.0, 10.0)  # resolutions acceptees par l'API (m)

# ---- grille du calcul raster (cf dem/grid.py) ----
COARSE_RESOLUTIONS = (5.0, 10.0)   # premiere passe sur toute la zone : la plus fine qui tient
FINE_RESOLUTIONS = (1.0, 2.0)      # deuxieme passe, dans un couloir autour des traces grossiers
CORRIDOR_BUFFERS_M = (100, 300)    # demi-largeur du couloir, elargie si rien ne passe
BBOX_MARGINS_M = (4000, 3000, 2000, 1500, 1000)   # marge essayee, de la plus large a la plus courte
# budget memoire d'un calcul (Mo) : un serveur de 2 a 4 Go doit en porter un sans tomber
CALC_MAX_MB = int(os.environ.get("ALPINEROUTE_CALC_MAX_MB", "1400"))
# pic mesure = base + Mpx x cout, au-dessus des 6 pics releves de 3 a 42 Mpx (a froid)
CALC_BASE_MB = 370
CALC_MB_PER_MPX = 45

# ---- pathfinding ----
MAX_ROUTE_POINTS_API = 5000  # sous-echantillonnage si plus

# ---- routes alternatives (penalty method) ----
PENALTY_MULTIPLIER = 5.0        # facteur penalite sur le chemin optimal
PENALTY_BUFFER_PX = 15          # minimum garanti en px
PENALTY_BUFFER_M = 50           # buffer minimum en m
DEFAULT_ALTERNATIVE_ROUTES = 2  # sans demande explicite
MAX_ALTERNATIVE_ROUTES = 5      # max pour l'API

# ---- zones utilisateur ----
ZONE_TYPES = ("crevasse", "serac", "cornice", "rockfall", "forbidden", "custom")  # types valides
