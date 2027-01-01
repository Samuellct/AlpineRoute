# Izardo

Tu choisis un départ, une arrivée et ton niveau. L'app calcule l'itinéraire à pied et te montre les passages difficiles avant que tu partes.

Elle couvre la randonnée et l'alpinisme d'été, sur le massif du Mont-Blanc d'abord. Elle dit, tronçon par tronçon, d'où vient le tracé (sentier OpenStreetMap, trace GPX, calcul sur le relief) et où il dépasse le niveau choisi.

Un tracé calculé n'a pas été parcouru. Il se relit sur une carte avant de partir, et l'app ne connaît ni les crevasses, ni les chutes de pierres, ni les conditions du jour.

Izardo vient de l'isard, le chamois des Pyrénées. Le dépôt et le paquet Python gardent le premier nom du projet, AlpineRoute.

Présentation du projet : [samuel-lecomte.fr](https://www.samuel-lecomte.fr/fr/projects/personal/alpine-route)

## Fonctionnalités

- Routage adaptatif : réseau OSM (Valhalla), hybride (réseau + hors-piste), ou raster pur sur grille lidar
- Graphe de traces GPX alpinisme avec connexion au réseau OSM
- Téléchargement automatique des données lidar MNT IGN (50 cm natif, échantillonnage 0.5 - 10 m)
- Fallback Copernicus GLO-30 pour les zones hors France
- Coût en temps de marche : sens de la pente, versant, rugosité, couverture du sol, glacier, sentiers OSM, barrières
- Intégration contours glaciaires et occupation du sol BD TOPO (RGI 7.0 et ESA WorldCover en complément), sentiers/barrières OSM
- Recherche de lieux par nom (Nominatim)
- Recherche de chemin compilée (numba) sur la grille, selon le sens de marche
- Export GPX
- API REST, calcul asynchrone, suivi de progression SSE

## Stack technique

**Backend** : Python 3.12 (Miniforge), FastAPI, NumPy, SciPy, Rasterio, GDAL, numba, GeoPandas, Shapely

**Frontend** : Vite, React, MapLibreGL, TailwindCSS

**Routage réseau** : Valhalla (Docker), PBF Alps via Geofabrik

**Données** : IGN Lidar HD MNT, IGN BD TOPO, RGI 7.0, ESA WorldCover 10 m, OSM PBF Alps, Copernicus GLO-30

## Structure du projet

```
AlpineRoute/
├── backend/
│   └── alpineroute/
│       ├── config.py          # constantes et paramètres
│       ├── pipeline.py        # orchestration du calcul
│       ├── stages/            # les étages du calcul, un par module
│       ├── utils.py           # fonctions partagées
│       ├── dem/               # téléchargement lidar MNT, analyse terrain
│       ├── cost/              # surface de cout, radiation, sentiers, barrières
│       ├── routing/           # pathfinding, Valhalla, hybride, export
│       ├── alpine/            # indexation traces GPX, graphe overlay
│       ├── api/               # FastAPI endpoints
│       └── db/                # SQLite schema + CRUD
├── frontend/                  # app React
├── data/gpx/                  # traces alpinisme (index.json)
├── docs/                      # documentation
├── docker/                    # Dockerfile backend
└── docker-compose.yml         # backend + frontend + Valhalla
```

## Installation

Le plus simple avec Docker :

```bash
git clone https://github.com/Samuellct/AlpineRoute.git
cd AlpineRoute
docker compose up --build
```

Frontend sur http://localhost:3000, API sur http://localhost:8000/docs.

Pour l'installation locale (conda + npm), voir le [guide d'installation](docs/installation.md).

## Utilisation

```bash
# avec Docker
docker compose up

# ou en local (deux terminaux)
# Terminal 1 : backend
conda activate alpineroute
uvicorn backend.alpineroute.api.main:app --reload --port 8000

# Terminal 2 : frontend
cd frontend
npm run dev
```

## Données et licences

| Source | Résolution | Couverture | Licence |
|--------|-----------|------------|---------|
| IGN Lidar HD MNT | 50 cm | France métropolitaine | Etalab 2.0 |
| IGN BD TOPO V3 | vectoriel | France | Etalab 2.0 |
| Copernicus GLO-30 | environ 30 m | mondiale | libre, crédit demandé |
| RGI 7.0 | contours vectoriels | mondiale | CC BY 4.0 |
| ESA WorldCover v200 | 10 m | mondiale | CC BY 4.0 |
| Copernicus Sentinel-2 L2A (neige) | 20 m | massif du Mont-Blanc, 30 derniers jours | libre, « données Copernicus Sentinel modifiées » |
| OSM PBF Alps | réseau de chemins | arc alpin | ODbL |

## Ce qui est mesuré

Le banc compare les tracés à des traces relevées par des marcheurs. Un tracé est réussi quand 80 % de sa longueur reste à moins de 60 m de la trace humaine, et inversement. Lecture du 30/12/2026 sur 167 trajets mis de côté (`backend/bench/results/control.md`) :

| terrain | tracés réussis | cible |
|---|---|---|
| sentier | 52 sur 83 (63 %) | 50 % |
| mixte | 7 sur 24 (29 %) | 40 % |
| hors sentier | 5 sur 60 (8 %) | 30 % |

Hors sentier, la cible est loin : le tracé calculé donne une idée du passage, à vérifier sur place. La neige probable vient d'une règle par mois et par altitude ; sur 304 sorties enneigées gardées pour le contrôle, 98,8 % étaient signalées, et 56 % des sorties sans neige l'étaient aussi (`backend/bench/results/snow.json`). Pour une sortie proche, la neige vue par satellite s'y ajoute ; elle n'efface jamais l'alerte du mois (`backend/bench/results/snow_image.json`).

## Statut du projet

Usage personnel : pas de version en ligne, le calcul tourne en local. Versions et changements : [CHANGELOG](CHANGELOG.md).

Détails dans la [documentation technique](docs/README.md).

## Licence

Code : [MIT](LICENSE). Traces GPX de `data/gpx/` : [CC BY-SA 4.0](data/gpx/LICENSE).
