# config centralisee -- tous les params du pipeline

import math
import os

# ---- chemins de base ----
# en dev: relatif au repo. En prod/docker: surcharge via env vars
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("ALPINEROUTE_DATA_DIR", os.path.join(BASE_DIR, "data"))  # base sqlite, gpx, osm, rgi
# caches lourds (MNT, cout, osm) : a part pr pouvoir les mettre sur un autre disque
CACHE_DIR = os.environ.get("ALPINEROUTE_CACHE_DIR", os.path.join(DATA_DIR, "cache"))
DEM_CACHE_DIR = os.path.join(CACHE_DIR, "dem")       # dalles MNT telecharges
COST_CACHE_DIR = os.path.join(CACHE_DIR, "cost")     # surfaces de cout serialisees npz
COST_CACHE_MAX_AGE_DAYS = 90    # TTL cache en jours
# plafond disque du cache de cout (Mo), eviction LRU au-dela ; 171 a 437 Mo par grosse entree
COST_CACHE_MAX_MB = int(os.environ.get("ALPINEROUTE_COST_CACHE_MAX_MB", "5000"))
COST_CACHE_VERSION = "2.11.0"    # bump pour invalider les anciens caches
# donnees preparees sur le PC et datees (cf backend/scripts/build_*.py), lecture seule
EDITION_DIR = os.environ.get("ALPINEROUTE_EDITION_DIR", os.path.join(DATA_DIR, "edition"))
RGI_DIR = os.path.join(DATA_DIR, "rgi")         # shapefiles glaciers RGI 7.0
DB_PATH = os.environ.get("ALPINEROUTE_DB_PATH", os.path.join(DATA_DIR, "alpineroute.db"))  # sqlite
GPX_DIR = os.path.join(DATA_DIR, "gpx")          # traces GPX importees
GPX_INDEX_PATH = os.path.join(GPX_DIR, "index.json")  # index des traces
LOCAL_GPX_DIR = os.environ.get("ALPINEROUTE_LOCAL_GPX_DIR", "")  # traces privees de ce PC, meme format, jamais publiees

# graphe GPX overlay (Phase 11)
GPX_SIMPLIFY_M = 1            # Douglas-Peucker : la trace a 1 m pres (un point tous les 10 m coupait les virages)
GPX_HOLE_M = 200              # saut entre deux points d'un releve : au-dela, la trace est coupee la
GPX_SEGMENT_GAP_M = 30        # deux segments d'un meme fichier plus eloignes que ca restent separes
GPX_LOOSE_M = 50              # bout de trace pas raccorde mais si pres d'une autre : signale a l'import
GPX_DRAWN_M = 8               # a cette distance d'une trace dessinee, l'itineraire la suit
GPX_MERGE_TOLERANCE_M = 12    # bout de trace si pres d'une autre : raccorde
GPX_CROSSING_M = 100          # croisements avec les sentiers : un point d'entree tous les 100 m au plus
GPX_ON_TRACE_M = 25           # point si pres d'une trace : on est dessus
GPX_TRIES = 3                 # meilleures paires entree-sortie refaites en entier
GPX_MIN_USE_M = 200           # trace suivie sur moins que ca, ou moins de 5 % du trajet : sans interet
GPX_PORTAL_SNAP_M = 350       # max dist snap pour portal Valhalla
GPX_CORRIDOR_RATIO = 0.50     # largeur corridor = 50% de la dist start-end
GPX_CORRIDOR_MIN_M = 4000     # corridor minimum 4km
GPX_ROUTE_TRAIL_COST = 0.50   # trail_cost des traces "route", au plancher de TRAIL_COST_RANGE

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

# ---- allure du calcul (Wood et al. 2023, PLOS ONE, tab. 2) ----
# v = exp(1.58 + b * versant + c * marche + d * marche^2), pentes en deg, marche > 0 en montee
# durees reelles / calculees sur les traces du massif : 0,99 sur sentier (Tobler 0,85)
FLAT_SPEED_KMH = math.exp(1.58)      # 4,85 km/h
WALK_SLOPE = 0.00965                 # -c
WALK_SLOPE_SQ = 0.00187              # -d
# au-dela, Wood s'effondre (5 fois trop lent a 40 deg) alors que la vitesse verticale reelle se
# maintient : 604 m/h en montee (541 a 695), 753 en descente (671 a 806), cf bench/results/calibration.json
STEEP_WALK_DEG = 20
VERTICAL_SPEED_UP_MH = 600
VERTICAL_SPEED_DOWN_MH = 750

# ---- pente ----
SLOPE_SMOOTH_M = 2.0            # sigma du lissage du MNT avant la pente (m)

# ---- pente et profil, hors sentier (choix d'auteur, aucune source ne fixe ces seuils) ----
SLOPE_LIMIT_DEG = {1: 30, 2: 30, 3: 30, 4: 40, 5: 45, 6: 45}   # par cotation max du profil
STEEP_DEG = 45                  # passage signale, et limite de la marche sans escalade (STRIDE)
CLIMB_LIMIT_DEG = 60            # randonnee avec escalade : ressauts entre STEEP_DEG et ici
ALPINE_FREE_DEG = 55            # alpinisme (crampons, piolets, corde) : libre jusque la
ALPINE_LIMIT_DEG = 75           # alpinisme : ressauts jusque la, mur au-dela
CLIMB_HEIGHT_M = 60             # denivele max d'un ressaut ; plus haut, la barre entiere est fermee
# bornes des reglages du marcheur : pente libre hors sentier (deg) par activite, et allure (1 = celle du modele)
MAX_SLOPE_RANGE = {"hiking": (20, 45), "alpinism": (30, 60)}
PACE_RANGE = (0.7, 1.5)
STEP_FACTOR = 4                 # a plus de ALPINE_FREE_DEG : un ressaut se franchit au plus court, on ne le longe pas
STEEP_GAP_M = 5                 # passages plus proches que ca : un seul
ENDPOINT_CLEAR_M = 30           # rien n'est ferme si pres du depart et de l'arrivee

# ---- hors sentier non verifie (relief a 30 m) ou interdit (espace protege) ----
OFFTRAIL_TOUCH_M = 100          # cumul tolere et signale ; au-dela, alternative seulement (choix d'auteur)
# trace fini, hors sentier : au-dela de la pente du profil sur plus de BEYOND_RUN_M d'affilee (ou BEYOND_CLIMB_RUN_M si le
# profil admet des ressauts), ou en randonnee de CLIFF_RUN_M a plus de CLIFF_DEG, alternative seulement. Memes limites que le banc
BEYOND_RUN_M = 20
BEYOND_CLIMB_RUN_M = 40
CLIFF_DEG = 60
CLIFF_RUN_M = 5
CLOSED_FACTOR = 5               # rouvert faute de mieux, ce terrain coute plus cher : en faire le moins possible

# ---- glacier ----
# choix d'auteur : evite s'il existe un passage hors glacier au plus 2 fois plus long en temps
GLACIER_AVOIDANCE = 2.0
# profil sans glacier : ce qui passe pour de l'imprecision des contours, pas pour une traversee
GLACIER_TOUCH_M = 20            # longueur cumulee toleree sur un itineraire
GLACIER_EDGE_M = 5              # bord ignore quand le trace suit la grille

# ---- cost function : rugosite ----
ROUGHNESS_RADIUS_M = 2.0            # voisinage de l'asperite (STRIDE, Campbell et al. 2024)
# allure x (1 + 1.5 * rugosite en m). Choix : les traces ne permettent pas de la mesurer (meilleure valeur 0,
# intervalle 0 a 3,2, cf bench/results/calibration.json). Le 16.5 publie donne ici des durees deux fois trop longues
ROUGHNESS_PER_M = 1.5

# ---- versant : ralentit meme en traversee (Wood, meme tableau, -b) ----
HILLSLOPE_OFF_TRAIL = 0.00731       # allure x exp(k * pente du versant en deg)
HILLSLOPE_ON_TRAIL = 0.00389

# ---- resume de l'itineraire (affichage) ----
DPLUS_THRESHOLD_M = 5.0             # variation d'altitude plus petite : bruit du relief
DPLUS_SMOOTH_M = 25.0               # profil lisse avant de cumuler : sinon le total depend de l'endroit ou l'echantillon commence
# duree ecoulee (pauses comprises) / duree de marche du modele : P25, mediane, P75, P90
# 26 traces horodatees, chacune pese autant. P90 sert a l'heure limite de depart : arrondi au-dessus, plus 10 %
# (choix d'auteur) pour ne jamais passer sous la DIN 33466, qui ne compte pourtant aucune pause
DURATION_FACTORS = {"hiking": (1.05, 1.2, 1.6, 2.2), "alpinism": (1.45, 1.8, 2.2, 3.85)}
# sans acclimatation, bornes hautes allongees : VO2max -6,3 % par 1000 m (Wehrlin et Hallen 2006)
# choix d'auteur : appliquee telle quelle a la duree, et seulement au-dessus de 2500 m
HYPOXIA_PER_KM = 0.063
HYPOXIA_ABOVE_M = 2500
# neige probable au-dessus de cette altitude (m), par mois, glacier compris. Calee sur des sorties datees du massif,
# cf bench/snow.py et bench/results/snow.json : ne pas changer ici sans refaire le calage
SNOW_LIKELY_ABOVE_M = {1: 1200, 2: 1300, 3: 1400, 4: 1500, 5: 1800, 6: 2300,
                       7: 2800, 8: 2800, 9: 2600, 10: 2100, 11: 1600, 12: 1400}
# neige vue par satellite (snow/) : grilles a 20 m du massif, lues par une tache de fond
SNOW_WATCH = os.environ.get("ALPINEROUTE_SNOW_WATCH", "1") == "1"   # 0 : aucun releve, la regle par mois seule
SNOW_CACHE_DIR = os.path.join(CACHE_DIR, "snow")
SNOW_CACHE_MAX_MB = 200
SNOW_KEEP_DAYS = 30
SNOW_CHECK_S = 6 * 3600
SNOW_RETRY_S = 1800
# choix d'auteur : une image vaut jusqu'a 15 jours. Elle ajoute de la neige, elle n'en retire jamais :
# sur 181 sorties datees, effacer perd des alertes justes sans oter de fausses (bench/results/snow_image.json)
SNOW_WINDOW_DAYS = 15
# troncons types (choix d'auteur)
SEGMENT_MIN_M = 20              # un changement plus court rejoint le troncon d'avant
SEGMENT_GAP_M = 50              # une alerte qui s'interrompt moins que ca ne s'arrete pas
HAZARD_CLIFF_M = 50             # au pied d'une falaise : une pente de plus de CLIFF_DEG a moins de ca
HAZARD_RISE_M = 10              # et plus haute que le trace d'au moins ca
SUN_SEGMENT_M = 100                 # longueur des troncons d'ensoleillement

# ---- cost function : occupation du sol ----
# entre 1 et 2, rien ne fait mur (les lacs passent par les obstacles). Foret et lande : les traces
# reelles n'y sont pas plus lentes que dans l'herbe (6 traces chacune), pente et rugosite suffisent
LANDCOVER_MULTIPLIERS = {
    "unknown": 1.0,
    "grass": 1.0,
    "mineral": 1.0,        # la rugosite du MNT le compte deja
    "shrub": 1.0,
    "open_forest": 1.0,
    "forest": 1.0,
    "building": 2.0,       # franchissable : un refuge peut etre l'arrivee
    "lake": 2.0,           # hors edition seulement, sinon obstacle
}
WORLDCOVER_URL_PATTERN = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"  # S3 public ESA

# ---- OSM / sentiers & barrieres ----
# vitesse relative a un sentier T1 / T2, calee sur les traces horodatees ; T4 a T6 mesures ensemble
TRAIL_SPEED = {
    "paved": 1.0,
    "gravel": 1.0,
    "road": 1.0,
    "trail_t1t2": 1.0,
    "trail_default": 0.96,
    "track_soft": 1.0,
    "trail_t3": 0.87,
    "trail_t4": 0.75,
    "trail_t5": 0.75,
    "trail_t6": 0.75,
}
TRAIL_PREFERENCE = 0.85          # entre 0,5 et 1 : un sentier vaut un detour, pas des km
TRAIL_COST_RANGE = (0.5, 0.95)   # bornes, y compris pour les segments enregistres
TRAIL_COST_MULTIPLIERS = {k: min(TRAIL_PREFERENCE / v, TRAIL_COST_RANGE[1]) for k, v in TRAIL_SPEED.items()}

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
VALHALLA_BASE_URL = os.environ.get("ALPINEROUTE_VALHALLA_URL", "http://127.0.0.1:8002")  # conteneur Docker
VALHALLA_TIMEOUT_S = 30           # timeout appel /route (sec)
VALHALLA_RETRY_DELAYS_S = (1, 2, 4, 6)   # reprise sur coupure : 13 s en tout, un redemarrage passe
VALHALLA_STATE_TTL_S = 30         # duree de vie du dernier etat connu (up / down)
VALHALLA_MAX_HIKING_DIFFICULTY = 4   # echelle 1-6 = T1-T6 (sac_scale osm) ; defaut si pas de profil, avant 6 = T6 ouvert sans le dire
PROFILE_MAX_EXCLUDE_LOCATIONS = 50   # limite valhalla par defaut (service_limits.max_exclude_locations)
PROFILE_MAX_REROUTES = 3             # tours d'exclusion des troncons hors profil
EXCLUDE_PERIMETER_M = 9900           # zones interdites passees a valhalla (max_exclude_polygons_length : 10 km)
UNGRADED_WARN_KM = 0.1               # sentier sans cotation : permis, signale a partir de la
UNGRADED_STEEP_DEG = 40              # et appuye en T1 / T2 sur un versant plus raide
VIA_FERRATA_IDS_PATH = os.path.join(DATA_DIR, "osm", "via_ferrata_ids.json")  # repli si pas d'edition
VALHALLA_ELEVATION_INTERVAL_M = 30  # pas d'echantillonnage altitude le long de la route (m)
VALHALLA_DETOUR_THRESHOLD = 3.0   # ratio dist_valhalla / vol_oiseau
# au-dela, ou si le raccord est long : le hors sentier est calcule aussi, et compare en duree
DETOUR_CHECK_RATIO = 2.5
DETOUR_MAX_SLOWDOWN = 1.1       # reseau a peine plus lent : garde
# choix d'auteur : la ou des sentiers menent a destination, on ne coupe pas
DETOUR_HIKING_SLOWDOWN = 2.0    # randonnee : hors sentier seulement si les sentiers doublent la duree
DETOUR_SERVED_M = 200           # alpinisme : un trace qui ne s'eloigne pas plus des sentiers ne fait que couper leurs lacets
# choix d'auteur : une face calculee ne passe pas devant un chemin ou une course connus, tant qu'ils ne doublent pas la duree
CLIMB_DEG = 45
CLIMB_MAX_M = 40                # cumul hors sentier a plus de CLIMB_DEG : au-dela, c'est de la grimpe
CLIMB_MAX_SLOWDOWN = 2.0
# arbitre entre sentiers, traces GPX et hors sentier (choix d'auteur)
CHOICE_MARGIN = 0.10            # le moins difficile reste devant tant qu'un autre ne gagne pas 10 % de sa duree
HARD_STEP_KM = 0.1              # difficulte : longueurs par cotation comparees au doublement pres, a partir de 100 m
VARIANT_MAX_SLOWDOWN = 2.0      # course connue plus lente : proposee jusqu'a deux fois la duree du premier choix
VARIANT_MIN_SHARE = 0.5         # et seulement si l'itineraire la suit sur la moitie de sa longueur
# alpinisme : hors sentier toujours calcule et compare. Eteint tant que le jeu de controle ne l'a pas confirme
OFFTRAIL_ALWAYS = os.environ.get("ALPINEROUTE_OFFTRAIL_ALWAYS", "0") == "1"
VALHALLA_MIN_DIRECT_M = 500       # en dessous, pas de test detour

# jonctions : du point demande au reseau, a pied, vers l'accroche qui donne le trajet le plus court
JUNCTION_CANDIDATES = 20          # accroches comparees par extremite (1 % de mieux au plus a 50)
JUNCTION_RADIUS_M = 1000          # au-dela on ne cherche plus le reseau
JUNCTION_RESOLUTION_M = 5.0       # maille des recherches autour des points
JUNCTION_REPLAYS = 3              # meilleures paires refaites en entier, departagees avec nos vitesses
JUNCTION_STEEP_MAX_M = 100        # trace GPX plus raide que le profil : signalee jusque la, hors profil au-dela
JUNCTION_STEEP_FACTOR = 5         # et ces metres-la coutent plus cher, pour en faire le moins possible
JUNCTION_GAP_M = 25               # la route doit partir et arriver aux accroches, a ca pres
JUNCTION_TRACED_M = 25            # raccord plus long que ca : refait a maille fine, ou signale si non trace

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
# pages autorisees a appeler l'API : docker (3000), vite (5173), /docs (8000)
CORS_ORIGINS = os.environ.get("ALPINEROUTE_CORS_ORIGINS", ",".join(
    f"http://{h}:{p}" for h in ("localhost", "127.0.0.1") for p in (3000, 5173, 8000))).split(",")
ALLOWED_HOSTS = os.environ.get("ALPINEROUTE_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
MAX_BODY_BYTES = 1_000_000      # une zone de 5000 sommets tient dans 200 Ko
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
WIDE_BUFFERS_M = (1000, 600, 300)  # rien ne passe : couloir large la ou les murs sont les plus minces
WIDE_TRIES = 2                     # endroits essayes
WIDE_WALL_M = 150                  # murs a traverser au plus ; davantage, c'est ferme pour de bon
FINE_RESOLUTIONS = (1.0, 2.0)      # deuxieme passe, dans un couloir autour des traces grossiers
CORRIDOR_BUFFERS_M = (100, 300)    # demi-largeur du couloir, elargie si rien ne passe
BBOX_MARGINS_M = (4000, 3000, 2000, 1500, 1000)   # marge essayee, de la plus large a la plus courte
# budget memoire d'un calcul (Mo) : un serveur de 2 a 4 Go doit en porter un sans tomber
CALC_MAX_MB = int(os.environ.get("ALPINEROUTE_CALC_MAX_MB", "1400"))
# pic mesure = base + Mpx x cout, au-dessus des 6 pics releves de 3 a 42 Mpx (a froid)
CALC_BASE_MB = 370
CALC_MB_PER_MPX = 45
CALC_MARGIN_MB = 150        # le modele tombait jusqu'a 8 % trop bas

# ---- pathfinding ----
HALF_TURN_S = 10                # un demi-tour coute ce temps : des lacets larges, pas des dents de scie
TURN_LANE_M = 40                # demi-largeur ou les lacets se cherchent, autour du trace fin
TURN_STEEP_DEG = 40             # versant plus raide, ou au-dessus d'une barre : presque pas de lacet
TURN_STEEP_FACTOR = 30          # le demi-tour y coute tant de fois plus
TURN_DROP_M = 50                # "au-dessus d'une barre" : elle commence a moins que ca dans la pente
TURN_MAX_CELLS = 3_000_000      # environ 100 octets par cellule ; au-dela, on garde le trace a 8 directions
SMOOTH_M = 9                    # lissage du trace rendu (m)
MAX_ROUTE_POINTS_API = 5000  # sous-echantillonnage si plus

# ---- routes alternatives (penalty method) ----
PENALTY_MULTIPLIER = 5.0        # facteur penalite sur le chemin optimal
PENALTY_BUFFER_PX = 15          # minimum garanti en px
PENALTY_BUFFER_M = 50           # buffer minimum en m
DEFAULT_ALTERNATIVE_ROUTES = 2  # sans demande explicite
MAX_ALTERNATIVE_ROUTES = 5      # max pour l'API

# ---- zones utilisateur ----
ZONE_MULT_MAX = 10_000      # multiplicateur de cout, meme borne que le formulaire
ZONE_MAX_POINTS = 5000
NAME_MAX_CHARS = 200
LINE_MAX_POINTS = 20_000      # ligne fournie a relire
GLACIER_BBOX_MAX_DEG = 5    # cote max demandable d'un coup (lit et reprojette tous les contours)
ZONE_TYPES = ("crevasse", "serac", "cornice", "rockfall", "forbidden", "custom")  # types valides
