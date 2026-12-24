# config centralisee -- tous les params du pipeline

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
COST_CACHE_VERSION = "2.4.0"    # bump pour invalider les anciens caches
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

# ---- cost function : Tobler ----
TOBLER_BASE_SPEED_KMH = 6.0    # vitesse max de la fct Tobler (terrain plat)
TOBLER_OPTIMAL_GRADIENT = 0.05  # pente optimale legere descente (~3 deg)
GRADIENT_CLIP = 10.0  # |gradient| max avant Tobler

# ---- pente ----
SLOPE_SMOOTH_M = 2.0            # sigma du lissage du MNT avant la pente (m)

# ---- cost function : penalite progressive pour les pentes ----
STEEP_ONSET_DEG = 35          # deg debut penalite
STEEP_FULL_DEG = 55           # deg de penalite maximale
STEEP_MAX_MULTIPLIER = 20.0   # x20 au-dela de STEEP_FULL_DEG

# ---- cost function : altitude ----
HYPOXIA_ALTITUDE_THRESHOLD = 1500       # debut effet altitude (m)
HYPOXIA_MODERATE_THRESHOLD = 2500       # palier ou le taux augmente
HYPOXIA_RATE_MODERATE = 0.01            # 1500-2500m
HYPOXIA_RATE_ACCLIMATIZED = 0.03        # >2500m, personne acclimatee
HYPOXIA_RATE_NOT_ACCLIMATIZED = 0.063   # >2500m, non acclimatee
HYPOXIA_MIN_CAPACITY = 0.3             # plancher capacite (jamais sous 30%)

# ---- cost function : aspect / saison ----
ASPECT_SUMMER_MONTHS = [6, 7, 8, 9]   # juin-sept = ete pour l'aspect
ASPECT_SOUTH_PENALTY_MAX = 0.5        # +50 % max sur face sud en ete
ASPECT_SOUTH_SLOPE_THRESHOLD = 30     # deg min pour appliquer la penalite sud
ASPECT_SOUTH_ALTITUDE_THRESHOLD = 2500  # altitude min pour penalite sud (m)
ASPECT_NORTH_PENALTY_MAX = 0.3        # +30 % max sur face nord en hiver
ASPECT_NORTH_SLOPE_THRESHOLD = 25     # deg min pour penalite nord

# ---- cost function : glacier ----
# couts eleves: crevasses, encordement, crampons obligatoires
GLACIER_COST_FLAT = 3.0             # pente < 10 deg (plat mais crevasses)
GLACIER_COST_MODERATE = 5.0         # 10-20 deg
GLACIER_COST_STEEP = 10.0           # 20-30 deg (zone de seracs)
GLACIER_COST_VERY_STEEP = 25.0      # > 30 deg (chutes de seracs, infranchissable)

# ---- cost function : rugosite ----
ROUGHNESS_CUT = 5.0               # max TRI en metres
ROUGHNESS_SCALE = 0.8               # cost = 1 + scale * TRI

# ---- cost function : hill slope (devers / pente laterale) ----
HILLSLOPE_ONSET_DEG = 25            # debut penalite
HILLSLOPE_SCALE = 0.8               # raideur de la penalite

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
# TODO: a remplacer par des vitesses par classe avec le nouveau cout
LANDCOVER_MULTIPLIERS = {
    "unknown": 1.0,
    "grass": 1.0,
    "mineral": 1.3,        # l'eboulis paie deja par la rugosite du MNT
    "shrub": 1.6,
    "open_forest": 1.6,
    "forest": 2.0,
    "building": 2.0,       # franchissable : un refuge peut etre l'arrivee
    "lake": 2.0,           # hors edition seulement, sinon obstacle
}
WORLDCOVER_URL_PATTERN = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"  # S3 public ESA

# ---- OSM / sentiers & barrieres ----
TRAIL_COST_MULTIPLIERS = {       # multiplicateur cout par type de sentier (<1 = bonus)
    "paved": 0.15,
    "gravel": 0.20,
    "road": 0.18,
    "trail_t1t2": 0.25,
    "trail_default": 0.30,
    "trail_t3": 0.40,
    "track_soft": 0.45,
    "trail_t4": 0.30,      # avant 0.55 trop faible vs terrain alpin
    "trail_t5": 0.35,      # avant 0.70
    "trail_t6": 0.45,      # avant 0.85
}

TRAIL_BUFFER_M = {               # largeur rasterisation sentier (m)
    "road": 3.0,
    "trail": 3.0,            # avant 1.5, trop etroit a 1m (3px -> decrochages)
    "alpine": 5.0,           # avant 3.0, elargir pour garder le pathfinder colle
}

# penalite proximite sentier: px proches d'un sentier mais hors sentier
TRAIL_PROXIMITY_BUFFER_M = 8.0
TRAIL_PROXIMITY_PENALTY = 5.0       # avant 2.5, renforce pour empecher les decrochages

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
AUTO_RESOLUTIONS = (2.0, 5.0, 10.0)   # maille sans demande explicite : la plus fine qui tient
BBOX_MARGINS_M = (4000, 3000, 2000, 1500, 1000)   # marge essayee, de la plus large a la plus courte
# budget memoire d'un calcul (Mo) : un serveur de 2 a 4 Go doit en porter un sans tomber
CALC_MAX_MB = int(os.environ.get("ALPINEROUTE_CALC_MAX_MB", "1400"))
CALC_ANISO_MAX_MB = int(os.environ.get("ALPINEROUTE_CALC_ANISO_MAX_MB", "4000"))  # mode precis, gourmand
# pic mesure = base + Mpx x cout, sur des calculs a froid de 3 a 30 Mpx
CALC_BASE_MB = 172
CALC_MB_PER_MPX = 121
CALC_MB_PER_MPX_ANISO = 530
CALC_MB_PER_MPX_HORIZON = 193       # 36 directions en float32 et leur calcul

# ---- warnings ----
ISOTROPIC_WARNING_DPLUS_M = 500  # seuil D+ pour warning isotrope

# ---- pathfinding ----
COST_NODATA_VALUE = 1e6     # cap pour eviter overflow
MAX_ROUTE_POINTS_API = 5000  # sous-echantillonnage si plus

# ---- routes alternatives (penalty method) ----
PENALTY_MULTIPLIER = 5.0        # facteur penalite sur le chemin optimal
PENALTY_BUFFER_PX = 15          # minimum garanti en px
PENALTY_BUFFER_M = 50           # buffer minimum en m
DEFAULT_ALTERNATIVE_ROUTES = 2  # sans demande explicite
MAX_ALTERNATIVE_ROUTES = 5      # max pour l'API

# ---- zones utilisateur ----
ZONE_TYPES = ("crevasse", "serac", "cornice", "rockfall", "forbidden", "custom")  # types valides
