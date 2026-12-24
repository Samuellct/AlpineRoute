# Installation

Deux Méthodes : Docker ou installation locale.

---

## Méthode 1 : Docker (recommandée)

Pré-requis : [Docker](https://docs.docker.com/get-docker/) avec Docker Compose.

```bash
git clone https://github.com/Samuellct/AlpineRoute.git
cd AlpineRoute
docker compose up --build
```

Ca lance le backend (port 8000), le frontend (port 3000) et Valhalla (port 8002).

- Frontend : http://localhost:3000
- API docs : http://localhost:8000/docs
- Health check : http://localhost:8000/health

**Valhalla** : le conteneur Valhalla télécharge le PBF Alps et build les tiles au premier lancement (une trentaine de minutes pour les Alpes). Tuiles et PBF restent dans `./data/valhalla` par défaut ; `valhalla_tiles/` peut être supprimé une fois `valhalla_tiles.tar` écrit. Sans Valhalla, le pipeline fonctionne en mode raster pur.

La base SQLite et les traces GPX restent dans `./data`, les caches lourds (dalles Lidar, mosaïques, coût, radiation) dans `./data/cache` par défaut. Pour mettre ces caches sur un autre disque, créer un fichier `.env` à la racine :

```
ALPINEROUTE_CACHE_HOST_DIR=D:/CodingData/AlpineRoute/cache
ALPINEROUTE_EDITION_HOST_DIR=D:/CodingData/AlpineRoute/edition
ALPINEROUTE_VALHALLA_HOST_DIR=D:/CodingData/AlpineRoute/valhalla
```

Tout persiste entre les arrêts et relances des containers.

Pour tout arrêter :

```bash
docker compose down          # garde les data
```

---

## Méthode 2 : Installation locale

### Pré-requis

- Python 3.11+ (via [Miniforge](https://github.com/conda-forge/miniforge))
- Node.js 22+ et npm
- Git
- ~2 Go d'espace disque pour les tuiles Lidar (varie selon la zone)

### Backend

Les libs géospatiales (GDAL, rasterio, pyogrio) doivent être installées via conda-forge, surtout sur Windows.

```bash
# créer l'env conda
conda create -n alpineroute python=3.11
conda activate alpineroute
conda install -c conda-forge gdal rasterio numpy scipy scikit-image geopandas shapely pyproj pyogrio networkx

# deps API
pip install fastapi "uvicorn[standard]" httpx gpxpy pydantic
```

Lancer le backend :

```bash
cd AlpineRoute/backend
conda activate alpineroute
uvicorn alpineroute.api.main:app --reload --port 8000
```

Vérifier : `curl http://localhost:8000/health` doit retourner `{"status":"ok"}`.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Le frontend tourne sur http://localhost:5173 en dev (avec proxy automatique vers le backend sur le port 8000 via vite.config.ts).

### Notes par OS

**Windows** : conda-forge obligatoire pour GDAL/rasterio. Ne pas mixer pip et conda pour les deps geospatiales, ca casse les DLL. Si `import rasterio` échoue avec une erreur DLL, réinstaller proprement via conda.

**Linux** : les wheels pip pour rasterio fonctionnent en général. Alternative : `apt install gdal-bin libgdal-dev` puis `pip install rasterio`.

---

## Premier lancement

Au premier calcul de route, le backend lit l'édition de données (voir [data-sources.md](data-sources.md)) si elle couvre la zone. Sinon il télécharge les tuiles MNT depuis l'api IGN (Lidar HD). Ca prend quelques minutes selon la zone et la connexion. Les tuiles sont cachées dans `data/cache/dem/` et réutilisées ensuite.

Structure du dossier data apres un premier calcul :

```
data/
├── cache/
│   ├── dem/          # tuiles lidar MNT IGN (.tif)
│   ├── cost/         # surfaces de coût pré-calculées (.npz)
│   └── radiation/    # angles d'horizon + radiation mensuelle
├── derived/          # grilles calculées (pente, rugosite...)
├── gpx/              # traces alpinisme (index.json + fichiers GPX)
├── rgi/              # contours glaciaires
└── alpineroute.db    # base SQLite
```

---

## Variables d'environnement

Optionnelles, valeurs par défaut adaptées au dev local.

| Variable | Defaut | Description |
|----------|--------|-------------|
| `ALPINEROUTE_DATA_DIR` | `<repo>/data` | Dossier data (cache lidar, SQLite) |
| `ALPINEROUTE_DB_PATH` | `<data>/alpineroute.db` | Chemin base SQLite |
| `ALPINEROUTE_CACHE_DIR` | `<data>/cache` | Caches lourds (MNT, coût, radiation), à mettre sur un disque rapide |
| `ALPINEROUTE_EDITION_DIR` | `<data>/edition` | Édition de données préparée sur le PC, lue sans réseau |
| `ALPINEROUTE_RADIATION_CACHE_MAX_MB` | `5000` | Plafond du cache de radiation, éviction LRU au-delà |
| `ALPINEROUTE_CALC_MAX_MB` | `1400` | Mémoire prévue pour un calcul ; fixe la maille et la marge |
| `ALPINEROUTE_CALC_ANISO_MAX_MB` | `4000` | La même chose en mode précis |
| `ALPINEROUTE_CORS_ORIGINS` | `*` | Origins CORS (séparés par des virgules) |
| `ALPINEROUTE_VALHALLA_URL` | `http://localhost:8002` | URL du service Valhalla |
| `ALPINEROUTE_LOG_LEVEL` | `INFO` | Niveau de log backend (DEBUG, INFO, WARNING) |
| `ALPINEROUTE_JOB_WORKERS` | `2` | Calculs menés en parallèle |
| `ALPINEROUTE_JOB_QUEUE` | `4` | Calculs en attente au-delà ; ensuite 429 |
| `ALPINEROUTE_JOB_TTL_S` | `900` | Durée de vie d'un job fini (résultat, calques) |
| `ALPINEROUTE_DEV_LAYERS` | `0` | `1` : calques Coût et Altitude du calcul (mode dev, actif dans `docker-compose.yml`) |

---

## Troubleshooting

**`ImportError: cannot import name '_gdal_array'`** ou erreur DLL rasterio sur Windows : l'install GDAL est cassée. Supprimer l'env conda et réinstaller proprement :
```bash
conda deactivate
conda env remove -n alpineroute
# puis reprendre la section Backend ci-dessus
```

**Port 8000 deja utilise** : soit un autre process tourne dessus, soit le backend a crash sans se fermer proprement. `lsof -i :8000` (Linux) ou `netstat -ano | findstr 8000` (Windows) pour trouver le PID.

**Timeout au téléchargement lidar** : l'API IGN peut être lente ou down temporairement. Relancer le calcul, le cache reprendra là où il en était. Si ça persiste, vérifier la connexion ou tester avec une bbox plus petite.

**Docker build lent** : le premier build telecharge les images Docker + pip install toutes les deps geospatiales (~700 MB). Les builds suivants utilisent le cache Docker et sont quasi-instantanes tant que requirements.txt ne change pas.
