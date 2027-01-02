# Architecture

## Vue d'ensemble

Izardo prend 2 coordonnées GPS (départ, arrivée) et calcule un itinéraire en montagne. Les portions sur sentier viennent de Valhalla, les traces de courses de la bibliothèque GPX, et le hors sentier d'une grille Lidar (8-connectée) où le coût de chaque cellule dépend de la pente, de la rugosité, des glaciers et du sol. Un arbitre compare ces moyens et choisit le premier itinéraire.

## Stratégies de routage

`strategy`, dans la réponse, dit d'où vient le premier itinéraire :

| stratégie | sens |
|---|---|
| `network` | sentiers OSM par Valhalla, raccords à pied aux deux bouts |
| `hybrid` | sentiers, puis hors sentier jusqu'au point demandé, ou l'inverse |
| `hybrid_bridge` | sentiers dont un détour est coupé par un court passage hors sentier |
| `gpx_hybrid` | trace de la bibliothèque, rejointe par les sentiers ou à pied |
| `raster` | hors sentier d'un bout à l'autre, ou repli si Valhalla ne répond pas |
| `out_of_profile` | rien ne tient dans le profil : itinéraires montrés en alternative seulement |

## Pipeline

```mermaid
flowchart LR
    A[Coords WGS84] --> N{Valhalla?}
    N -- ok --> V[Route reseau]
    N -- hybride --> G[GPX graph]
    G --> R[Raster hors-piste]
    N -- miss --> B[Bbox L93]
    B --> CC{Cache cout?}
    CC -- hit --> F2[Load cache]
    CC -- miss --> C[MNT edition, sinon lidar IGN]
    C --> D[Mosaic + crop]
    D --> E[Terrain: pente, rugosite]
    E --> F[Surface de cout]
    GL[Glaciers BD TOPO, RGI] --> F
    WC[Occupation du sol] --> F
    OSM[Sentiers + barrieres OSM] --> F
    F --> F2
    F2 --> I[A* compile, 5 m puis 1 ou 2 m]
    R --> I
    I --> J[Export GPX / GeoJSON]
    V --> J
    J --> K[API / Frontend]
```

## Modules

Le code backend est dans `backend/alpineroute/` :

| Module | Fichier(s) | Rôle |
|--------|-----------|------|
| `config` | `config.py` | Constantes et parametres du pipeline. Aucune constante magique dans les autres modules. |
| `utils` | `utils.py` | I/O raster, reprojection, stats de trajet, exceptions custom. |
| `pipeline` | `pipeline.py` | Enchaînement des étages, et choix final entre réseau et hors-sentier. |
| `stages` | `stages/*.py` | Un module par étage : `network_plan`, `terrain`, `surface`, `path`, `assembly`, `control`, `persist`. `context` porte les objets qui circulent entre eux et la progression SSE, `features` la mise en forme GeoJSON. |
| `dem/download` | `dem/download.py` | Telechargement dalles IGN via WFS/WMS-R, fallback Copernicus GLO-30, assemblage en mémoire. Une dalle en échec est comptée, signalée, et rien n'entre en cache. |
| `dem/edition` | `dem/edition.py` | Lecture de l'edition de donnees locale : manifeste, tuiles MNT, couches vecteur. |
| `dem/terrain` | `dem/terrain.py` | Pente et aspect sur MNT lisse a 2 m (Horn's method via scipy), rugosite sur 2 m de rayon, independante de la maille. |
| `cost/surface` | `cost/surface.py` | Allure a plat de chaque cellule (s/m) : versant, rugosite, sol, glacier, sentiers. |
| `cost/cache` | `cost/cache.py` | Cache surface de cout. Cle = sha256(bbox+res+sources), stockage npz + JSON sidecar, TTL 90j. |
| `cost/steep` | `cost/steep.py` | Pentes fermees par le profil (randonnee, alpinisme), releve des passages raides. |
| `cost/radiation` | `cost/radiation.py` | Soleil le long d'un itinéraire : position (NOAA), ombre du relief, incidence sur le versant. Affichage seulement, hors du coût. |
| `routing/summary` | `routing/summary.py` | Résumé commun à tous les itinéraires : altitudes, dénivelé, durée, soleil par tronçon. |
| `cost/protected` | `cost/protected.py` | Espaces protégés de l'édition, et où ce profil ne doit pas quitter les sentiers. |
| `cost/landcover` | `cost/landcover.py` | Classes de sol de l'edition (repli WorldCover ESA en ligne), multiplicateurs par classe, lacs. |
| `cost/trails` | `cost/trails.py` | Sentiers OSM : lecture de l'edition, classification 12 niveaux, rasterisation sur grille lidar. |
| `cost/barriers` | `cost/barriers.py` | Barrieres OSM : rivieres, voies rapides, falaises infranchissables, detection ponts. |
| `cost/glacier` | `cost/glacier.py` | Contours des glaciers : BD TOPO de l'édition, RGI ailleurs. |
| `cost/zones` | `cost/zones.py` | Zones de l'utilisateur sur la grille, et contours interdits envoyés à Valhalla. |
| `snow` | `snow/scenes.py`, `snow/observed.py` | Neige vue par satellite : relevé en tâche de fond, puis lecture le long d'un tracé. |
| `dem/grid` | `dem/grid.py` | Marge et mailles des deux passes, sous le budget memoire. |
| `routing/engine` | `routing/engine.py` | Moteur A* compile (numba), cout par arete selon le sens de marche. |
| `routing/pathfinding` | `routing/pathfinding.py` | Chemin, variantes par penalite, couloir autour d'un trace. |
| `routing/valhalla_client` | `routing/valhalla_client.py` | Appels HTTP a Valhalla : reprise sur coupure (13 s), etat garde 30 s. |
| `routing/network` | `routing/network.py` | Client Valhalla : route, locate, matrice, status. |
| `routing/junction` | `routing/junction.py` | Raccords à pied entre les points demandés et le réseau. |
| `routing/choice` | `routing/choice.py` | Arbitre entre sentiers, traces GPX et hors sentier. Fonctions pures. |
| `routing/check` | `routing/check.py` | Tracé fini relu contre le profil, la cotation des sentiers, les zones, le relief à 30 m et les espaces protégés. |
| `routing/segments` | `routing/segments.py` | Tronçons typés : nature, source, cotation, pente, glacier, neige probable, dangers non évalués. |
| `routing/profile` | `routing/profile.py` | Itinéraire Valhalla qui reste dans la cotation du profil, tronçon par tronçon. |
| `routing/hybrid` | `routing/hybrid.py` | Assemblage route hybride : segments Valhalla + raster. |
| `routing/gpx_graph` | `routing/gpx_graph.py` | Réseau orienté des traces GPX (nœuds aux croisements, poids en temps), portails vers le reseau OSM. |
| `alpine/index` | `alpine/index.py` | Indexation traces GPX depuis index.json, sync SQLite. |
| `alpine/routes` | `alpine/routes.py` | Parsing GPX, conversion GeoJSON, cotations. |
| `evaluate` | `evaluate.py` | Ligne fournie (GPX ou GeoJSON) relue comme un itinéraire, sans la recalculer. |
| `gpx_export` | `gpx_export.py` | Fichier GPX : un `trkseg` par tronçon, réglages, avertissements, dates et crédits. |
| `calc_scope` | `calc_scope.py` | Annulation d'un calcul et lectures gardées le temps qu'il dure. |
| `geocode` | `geocode.py` | Recherche de lieu (Nominatim), une demande par seconde. |
| `api/main` | `api/main.py` | App FastAPI : adresses sous `/v1`, santé, administration. |
| `api/models`, `api/schemas` | `api/models.py`, `api/schemas.py` | Ce que l'API reçoit, ce qu'elle renvoie. `docs/openapi.json` en sort. |
| `api/jobs` | `api/jobs.py` | File de calcul bornée, suivi et annulation. |
| `api/guard` | `api/guard.py` | Refuse une écriture venue d'un autre site, ou trop grosse. |
| `api/tiles`, `api/layers`, `api/library` | `api/*.py` | Fichiers de carte par morceaux, calques du mode développeur, traces GPX pour la carte. |
| `db/schema` | `db/schema.py` | Schema SQLite : tables routes, zones, alpine_routes, terrain_segments. |
| `db/crud` | `db/crud.py` | Operations CRUD routes et zones. |

## Choix techniques

### Grille implicite, pas de graphe explicite

Le lidar MNT est directement utilisé comme grille de coût 8-connectée. Un MNT de 5000x5000 pixels contient 25 millions de noeuds. Construire un graphe explicite (NetworkX) prendrait des dizaines de Go de RAM. Le moteur (`routing/engine.py`) est un A* compilé par numba qui lit directement les tableaux NumPy et calcule chaque arête à la volée : monter, descendre ou traverser n'ont pas le même coût. Il relâche le verrou de Python, plusieurs calculs avancent en parallèle.

### Deux passes

Un premier calcul à 5 m couvre toute la zone (10 m si elle est trop grande). Chaque tracé est ensuite refait à 1 m, ou 2 m si la mémoire manque, dans un couloir de 100 m de part et d'autre, élargi à 300 m si rien ne passe. Une `resolution` demandée explicitement fait un seul calcul à cette maille.

### scipy.ndimage pour le terrain

Le calcul de pente (méthode de Horn) utilise `scipy.ndimage.convolve`.

### Valhalla pour le réseau

Valhalla tourne dans un conteneur Docker avec le PBF Alps (arc alpin complet). Le backend communique via HTTP. Si Valhalla est down, le pipeline bascule automatiquement en raster pur.

### Raccords au réseau

Quand le départ ou l'arrivée n'est pas sur un sentier, on ne saute pas au plus proche. Une recherche à 5 m donne la durée à pied jusqu'à 20 accroches dans un rayon de 1 km, la matrice de Valhalla donne les durées entre accroches, et les trois meilleures paires sont refaites en entier puis départagées avec les vitesses du modèle. Le raccord choisi est retracé à maille fine, avec les murs, glaciers et pentes du profil. S'il faut dépasser la pente du profil, c'est signalé jusqu'à 100 m, et l'itinéraire passe hors profil au-delà ou sur glacier. Hors de l'édition de données, le relief n'est pas sur place : le raccord n'est pas tracé et un avertissement le dit.

### Choix entre sentiers, traces GPX et hors sentier

Un seul arbitre (`routing/choice.py`) compare tous les candidats, avec la même durée de marche (`moving_hours`). L'ordre dans lequel ils arrivent ne change pas le résultat.

| candidat | d'où il vient |
|---|---|
| réseau habituel | Valhalla, réglages par défaut |
| réseau le plus court | Valhalla avec `shortest`, à la cotation du profil puis aux cotations plus basses. Par défaut Valhalla compte la cotation deux fois et écarte des sentiers plus rapides |
| trace GPX | voir `gpx-traces.md` |
| hors sentier | calculé si le réseau habituel dépasse 2,5 fois le vol d'oiseau, si ses raccords font plus de 500 m, ou si une trace GPX est en tête |

1. Chaque candidat est relu sur sa géométrie finale : cotation, via ferrata, glacier, pente, zones, relief à 30 m, espaces protégés. Hors profil, il ne peut plus être le premier choix. Une trace dessinée sur glacier non plus.
2. Entre sentiers et traces, on garde ceux qu'aucun autre ne bat d'au moins 10 % de leur durée, et le moins difficile l'emporte. La difficulté compare les longueurs par cotation, de la plus dure à la plus facile, au doublement près : 6,1 km de T2 ne sont pas plus durs que 5,8.
3. Le hors sentier passe devant si le plus rapide des chemins connus prend plus de 1,1 fois sa durée en alpinisme, 2 fois en randonnée. Un alpiniste reste aussi sur les sentiers si le tracé ne s'en éloigne jamais de plus de 200 m : couper des lacets ne compte pas. Exception : un hors sentier qui grimpe (plus de 40 m à plus de 45° loin des sentiers) reste derrière un chemin ou une course connus tant qu'ils ne doublent pas sa durée, et s'affiche ensuite sous le nom « Hors sentier raide ». Une course relevée pour l'essentiel passe alors devant, même si un bout est dessiné sur glacier. 40 m : la face de l'Aiguille du Midi côté Chamonix en compte 205, la Vallée Blanche 40 au plus.

Une course connue qui n'est pas retenue est proposée sous son nom, jusqu'à 2 fois la durée du premier choix et si l'itinéraire la suit sur la moitié de sa longueur.

`ALPINEROUTE_OFFTRAIL_ALWAYS=1` compare toujours le hors sentier en alpinisme. Éteint par défaut, voir `backend/bench/README.md`.

Les raccords tracés et la comparaison en durée avec le hors sentier demandent le relief sur place : ils ne valent que dans l'édition de données, donc autour du Mont-Blanc. Ailleurs, le point est accroché au sentier le plus proche et un détour se juge encore sur les distances (3 fois le vol d'oiseau). Au banc, REF-062, REF-066 et REF-067 surveillent ce cas.

### Relief à 30 m et espaces protégés

Hors sentier, les cellules à 30 m et celles d'un espace interdit au profil sont d'abord des murs. Si rien ne passe, elles rouvrent avec un surcoût, en gardant la pente du profil ; en dernier, le profil lui-même s'ouvre. Le contrôle final mesure ce qui reste sur le tracé : plus de 100 m au total, et il devient une alternative. À 30 m, les barres rocheuses disparaissent : 84 % des cellules fermées à un alpiniste sembleraient praticables.

### Réglages du marcheur

`max_slope_deg` et `max_step_m` remplacent la pente libre et la hauteur des ressauts tirées de la cotation ou de l'activité (`cost/steep.py`), pour les murs de la grille comme pour le contrôle final. `stay_on_trails` saute la comparaison avec le hors sentier dès qu'un chemin connu tient dans le profil. `avoid_glacier: false` retire le facteur glacier au moment de composer le coût : il est déjà dans la grille en cache, qui sert ainsi aux deux. `pace` ne change que les durées, et marcher vite ne baisse pas `p90_h`, d'où vient l'heure limite de départ. Sans ces champs, le calcul est celui de la cotation seule.

### Neige

La neige signale, elle ne change jamais le tracé.

1. Règle de base : une altitude par mois, calée sur des sorties datées (`backend/bench/results/snow.json`), puis abaissée de novembre à avril d'après la limite d'enneigement des bulletins de Météo-France (`snow_bulletins.json`).
2. Ce que dit le marcheur (`conditions`) : `snowy` prend le plus bas des seuils du mois et de ses deux voisins, `dry` ne garde l'alerte que sur glacier.
3. L'image, si la demande porte une `date` : la dernière qui voit le sol en chaque point, à 15 jours au plus avant la sortie. La neige vue s'ajoute à la règle. Un sol nu ne l'efface pas. C'est un choix d'auteur, par prudence : les deux règles ne diffèrent que sur quatre sorties sur 169, un écart non significatif. Nuage, bord de nuage, ombre, forêt et versant sombre : inconnu.

Les images sont des Sentinel-2 L2A publiques. Un fil du serveur interroge le catalogue au démarrage puis toutes les 6 heures, toujours pour le massif entier, et garde 30 jours de grilles à 20 m dans `<cache>/snow` (environ 0,2 Mo par jour, 200 Mo au plus). Le calcul ne lit que ces fichiers. `ALPINEROUTE_SNOW_WATCH=0` coupe le relevé. Mesures : `backend/bench/results/snow_image.json`.

### Caches

| dossier | contenu | vie |
|---|---|---|
| `dem` | dalles de relief hors de l'édition | sans limite |
| `cost` | grille de coût par zone, maille et version des données | 90 jours, 5 Go, la moins utilisée part d'abord |
| `snow` | neige vue, une grille par jour | 30 jours |

### SQLite

Le schéma stocke les itinéraires calculés, les zones de l'utilisateur et l'index des traces GPX.

### FastAPI + SSE

Le calcul peut prendre 10-30 secondes. `POST /v1/jobs` lance le calcul dans un thread et renvoie un `job_id`. Le client suit la progression via SSE sur `/v1/jobs/{job_id}/events`, ou en relisant `/v1/jobs/{job_id}`, et l'annule par un `DELETE`. SSE plutôt que WebSocket : plus simple, passe mieux les proxies, unidirectionnel suffit.

### Lambert-93 comme CRS de travail

Toutes les opérations raster se font en EPSG:2154 (Lambert-93). C'est le CRS natif des données IGN, il est métrique, et ça évite les distorsions aux latitudes alpines. La conversion WGS84 se fait uniquement en entrée/sortie.
