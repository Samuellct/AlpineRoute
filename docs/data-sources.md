# Sources de donnees

## Édition de données locale

Tout ce que le calcul peut préparer d'avance est rangé dans une édition datée, construite sur le PC et lue
sans réseau. `ALPINEROUTE_EDITION_DIR` donne le dossier ; `current.txt` y nomme la version active.

```
edition/
├── current.txt
└── 2026-12-29/
    ├── manifest.json    # sources, dates, licences, SHA-256 de chaque fichier
    ├── osm/             # trails.fgb, barriers.fgb, via_ferrata_ids.json
    ├── mnt/             # 1001-6544_dem.tif, _slope.tif, _aspect.tif (tuiles de 1 km, 1 m)
    ├── glaciers/        # glaciers.fgb
    ├── landcover/       # landcover.tif (2 m)
    ├── protected/       # areas.fgb
    ├── horizon/         # horizon.tif (10 m, 36 directions)
    └── map/             # fichiers de la carte affichée, avec leur propre manifest.json
```

| bloc | emprise | si on en sort |
|---|---|---|
| `mnt`, `landcover` | Mont-Blanc français, rectangle Lambert-93 de 31 x 34 km (728 dalles Lidar, le reste à 30 m) | MNT de l'IGN à la requête, avec avertissement s'il y manque des dalles, WorldCover en ligne |
| `horizon` | même rectangle ; relief jusqu'à 20 km autour, Copernicus 30 m au-delà du Lidar | pas de bande d'ensoleillement |
| `osm` | Alpes françaises et bordure (5,3 à 8,0 E, 43,6 à 46,6 N) | calcul sans sentiers ni obstacles, durée comptée hors sentier, avec avertissement |
| `protected` | espaces qui touchent ce rectangle | aucun espace connu, avec avertissement |
| `glaciers` | arc alpin | shapefiles RGI de `data/rgi/` |

Quand le départ et l'arrivée sont dans le périmètre, la zone de calcul s'arrête à son bord. À 0,5 m, plus fin
que l'édition, le MNT vient toujours de l'IGN.

Le relief du rectangle est complet : là où le Lidar HD s'arrête (Italie, Suisse, 31 % de la surface), il vient de
Copernicus à 30 m. L'écart entre les deux est repris tel quel au bord puis s'efface sur 300 m, et chaque cellule garde
son origine (`coarse_tiles` et `mixed_tiles` du manifeste, masques `*_coarse.tif`).

### Construire une version

```bash
cd backend
conda run -n alpineroute python scripts/build_osm.py <alps-AAMMJJ.osm.pbf> --version <v>
conda run -n alpineroute python scripts/build_edition.py --version <lidar>              # ~15 min, 11 Go lus à l'IGN
conda run -n alpineroute python scripts/build_edition.py --version <v> --base <lidar>   # trous comblés, quelques minutes
conda run -n alpineroute python scripts/build_glaciers.py --version <v>                 # RGI requis dans data/rgi/
conda run -n alpineroute python scripts/build_landcover.py --version <v>
conda run -n alpineroute python scripts/build_horizons.py --version <v>                 # ~2 min, 150 Mo
conda run -n alpineroute python scripts/build_protected.py --version <v> --n2000 <zip>  # adresse du zip en tête du script
conda run -n alpineroute python scripts/_edition.py tiles <v> http://localhost:8002 <dossier valhalla>
conda run -n alpineroute python scripts/_edition.py activate <v>                        # vérifie les empreintes, puis bascule
```

`_edition.py reuse <v> <ancienne> glaciers landcover horizon` reprend des blocs inchangés sans les recalculer.
`scripts/build_edition.py --version <v> --check` liste les dalles rééditées par l'IGN depuis la construction
(`date_edition` du WFS). Le MNT est gardé en COG LERC à 1 cm près ; la pente vient du MNT lissé à 2 m
(`SLOPE_SMOOTH_M`), comme sur la voie IGN.

Sentiers, liste des via ferrata et tuiles Valhalla doivent venir du même extrait OSM. `_edition.py tiles` le vérifie et
note la date des tuiles ; au démarrage et à chaque calcul, une différence est signalée (`data_mismatch`).

### Carte affichée

`map/` ne sert qu'à l'affichage. Son manifeste est à part : refaire le relief ou le fond ne périme ni le cache de coût ni
la mesure du banc. Le serveur envoie ces fichiers PMTiles par morceaux (`/v1/map`), sans réseau extérieur.

```bash
conda run -n alpineroute python scripts/build_relief.py --version <v> --sample   # taille estimée
conda run -n alpineroute python scripts/build_relief.py --version <v>            # ~4 min, 420 Mo, 500 Mo de Copernicus en cache
conda run -n alpineroute python scripts/build_basemap.py <alps-AAMMJJ.osm.pbf> --version <v> --planetiler <planetiler.jar>   # ~5 min, 300 Mo
```

`basemap.pmtiles` est le fond vectoriel, fait par [Planetiler](https://github.com/onthegomap/planetiler/releases/tag/v0.12.0) (Java 21 ou plus,
empreinte vérifiée par le script) selon `scripts/basemap.yml`. Il part du même extrait OSM que les sentiers du calcul, et le script refuse un
autre fichier : au moins 99,7 % des kilomètres calculables sont dessinés à moins de 5 m. S'y ajoutent les glaciers de l'édition et les courbes de
niveau du MNT, tous les 10 m sur le rectangle. `--work <dossier>` garde les étapes d'un essai à l'autre, `--bounds` et `--out` en font un petit.
Le style est dans `frontend/src/map/basemapStyle.ts`, les polices (Noto Sans, licence OFL) dans `frontend/public/fonts/`.

`relief.pmtiles` porte le Lidar à 1 m du rectangle jusqu'à 1,7 m par pixel, puis Copernicus à 30 m sur l'emprise des sentiers,
fondus l'un dans l'autre sur 300 m. Le long des traces du banc, l'altitude affichée s'écarte du Lidar de 0,1 m en médiane et de
moins de 2 m sur 99,9 % des points.

## IGN Lidar HD MNT

Modele numerique de terrain derive du programme national Lidar HD de l'IGN.

- **Produit** : MNT Lidar HD (Modele Numerique de Terrain)
- **Resolution native** : 50 cm
- **Resolution de travail** : 2 m par défaut, 5 ou 10 m si la zone est grande (`dem/grid.py`)
- **Couverture** : France metropolitaine
- **CRS** : EPSG:2154 (Lambert-93)
- **Format** : GeoTIFF, dalles de 1 km x 1 km
- **Acces** : API WFS pour la decouverte des dalles, WMS-R pour le telechargement.
- **Portail** : [cartes.gouv.fr](https://cartes.gouv.fr) (ex-Geoplateforme)
- **Licence** : Licence Ouverte Etalab 2.0 (reutilisation libre, attribution)

Hors de l'édition, le pipeline telecharge automatiquement les dalles qui intersectent la bbox de la requete, les assemble en mémoire et resample a la resolution demandee. Si une dalle ne vient pas, le calcul continue, le dit, et ne garde rien en cache.

## Copernicus GLO-30

MNT global utilisé comme fallback quand les data IGN ne sont pas disponibles (zones hors France).

- **Produit** : MNT Copernicus GLO-30
- **Resolution** : ~30 m (1 arc-sec)
- **Couverture** : Mondiale
- **CRS** : EPSG:4326 (WGS84 natif), reprojete en L93 par le pipeline
- **Format** : GeoTIFF COG, tuiles de 1 deg x 1 deg
- **Acces** : S3 public (`copernicus-dem-30m.s3.eu-central-1.amazonaws.com`)
- **Licence** : Licence libre (Copernicus data policy)

La resolution est 60x inferieure au Lidar HD.

## Glaciers : BD TOPO

En France, les contours viennent de la BD TOPO V3 (`surface_hydrographique`, nature « Glacier, névé »), chaque
contour gardant sa date. Au-delà de la frontière la BD TOPO n'a que de vieux tracés : le RGI prend le relais.

- **Acces** : WFS de la Géoplateforme, lu par `build_glaciers.py`
- **Licence** : Licence Ouverte Etalab 2.0

## RGI 7.0

Contours des glaciers hors de France, et repli sans édition. La plupart datent de 2003.

- **Produit** : Randolph Glacier Inventory version 7.0
- **Contenu** : Contours vectoriels (polygones) de tous les glaciers du monde
- **Format** : Shapefile
- **Region utilisee** : RGI region 11 (Europe centrale)
- **Acces** : Telechargement depuis [NSIDC](https://nsidc.org/data/nsidc-0770)
- **Licence** : CC-BY 4.0
- **Reference** : RGI 7.0 Consortium (2023). *Randolph Glacier Inventory - A Dataset of Global Glacier Outlines, Version 7.0.* NSIDC.

Les contours sont rasterisés sur la grille lidar MNT (même résolution, même emprise) pour produire un masque glacier/non-glacier.

### Telechargement manuel des shapefiles RGI

NSIDC requiert un compte (Earthdata Login) pour acceder aux fichiers.

1. Creer un compte sur [Earthdata](https://urs.earthdata.nasa.gov/users/new)
2. Aller sur la page du dataset : https://nsidc.org/data/nsidc-0770
3. Telecharger l'archive de la **region 11** (Central Europe) :
   `RGI2000-v7.0-G-11_central_europe.zip` (~20 Mo)
4. Extraire le zip. On obtient un dossier avec les fichiers shapefile
   (`.shp`, `.shx`, `.dbf`, `.prj`, `.cpg`)
5. Placer les fichiers dans `data/rgi/` a la racine du projet :
   ```
   data/rgi/
     RGI2000-v7.0-G-11_central_europe.shp
     RGI2000-v7.0-G-11_central_europe.shx
     RGI2000-v7.0-G-11_central_europe.dbf
     RGI2000-v7.0-G-11_central_europe.prj
     RGI2000-v7.0-G-11_central_europe.cpg
   ```

Le backend detecte automatiquement les shapefiles dans `$DATA_DIR/rgi/`.
Si le dossier est vide ou absent, le masque glacier est ignore (pas de crash).

### Docker : montage des donnees RGI

Pour rendre les donnees disponibles dans le conteneur, monter un volume
dans `docker-compose.yml` :

```yaml
backend:
  volumes:
    - ./data:/app/data
```

Les shapefiles dans `data/rgi/` seront accessibles au backend dans `/app/data/rgi/`.

## Espaces protégés

Contours : BD TOPO de l'IGN (`parc_ou_reserve`, Licence Ouverte 2.0) et réseau Natura 2000 du ministère italien de
l'Environnement (transmission de décembre 2025, CC BY 4.0). Règles de circulation à pied lues dans les textes le
29/12/2026, une par une, avec leur lien : `backend/scripts/protected_rules.json`.

| espace | règle pour le hors-sentier | texte |
|---|---|---|
| réserves des Aiguilles Rouges, de Carlaveyron, du Vallon de Bérard, des Contamines-Montjoie, de Passy, de Sixt-Passy | permis et signalé : le décret laisse le préfet réglementer, aucun arrêté l'interdisant n'a été trouvé, le gestionnaire demande de rester sur les sentiers | décrets de création |
| Mont-Blanc, site d'exception | alpinisme seulement | arrêté DDT-2020-1132 du 01/10/2020, art. 2-2-1 |
| Natura 2000 IT1204010, Mont-Blanc italien | interdit, sauf voies d'alpinisme et leurs approches | DGR 916 du 06/08/2024 |

Limites. L'arrêté du Mont-Blanc ne vise que la zone centrale (83 % du site), mais le contour public ne la distingue pas :
la règle vaut ici pour tout le site. Le recueil des actes de la préfecture n'a pas été dépouillé. Les fermetures
temporaires, le bivouac et les règles suisses ne sont pas couverts, ni la liste officielle des sentiers italiens.

## Occupation du sol : BD TOPO

Forêt, lande (`zone_de_vegetation`), lacs permanents (`surface_hydrographique`) et bâtiments (`batiment`) de la
BD TOPO V3, rasterisés à 2 m par `build_landcover.py`. WorldCover ne sert plus en France qu'à séparer l'herbe
du minéral là où la BD TOPO est muette.

## ESA WorldCover

Couverture du sol a 10 m. En altitude elle prend des éboulis pour de l'eau et des landes pour de la forêt.

- **Produit** : ESA WorldCover v200 (2021)
- **Resolution** : 10 m
- **Couverture** : Mondiale
- **Classes** : 11 classes de couverture du sol
- **CRS** : EPSG:4326 natif, reprojete en L93 (nearest neighbor pour donnees categorielles)
- **Format** : GeoTIFF COG
- **Acces** : S3 public via `/vsicurl/` (lecture fenetree, pas besoin de telecharger la tuile entiere)
- **Licence** : CC-BY 4.0
- **Reference** : Zanaga D. et al. (2022). *ESA WorldCover 10 m 2021 v200.*

Les multiplicateurs par classe sont definis dans `config.py` (`LANDCOVER_MULTIPLIERS`). Voir [cost-function.md](cost-function.md) pour le detail.

## Bulletins d'avalanche de Météo-France (règle de neige d'hiver)

Archive publique des bulletins du massif du Mont-Blanc, lue une fois pour caler la règle par mois. L'application n'en affiche rien : elle donne seulement le lien vers le bulletin du jour.

- **Source** : `files.data.gouv.fr/meteofrance/data/BULLETIN/BRA/`, Licence Ouverte 2.0
- **Lu** : limite d'enneigement continu en versant nord, 95 bulletins (les 8 et 22 du mois, novembre à mai, 2020 à 2026)
- **Script** : `backend/bench/snow_bulletins.py`, résultats dans `backend/bench/results/snow_bulletins.json`

## Sentinel-2 (neige vue)

Images publiques du programme Copernicus, lues par une tâche de fond du serveur. Une sortie proche y prend la neige visible.

- **Produit** : Sentinel-2 L2A, bandes verte, rouge, 1,6 µm et carte de classes (SCL)
- **Acces** : catalogue `earth-search.aws.element84.com`, fichiers COG sur S3 public, sans compte. La demande porte toujours sur le rectangle entier de l'édition
- **Rythme** : une image tous les 2 à 5 jours, en ligne 5 à 12 h après la prise de vue
- **Calcul** : neige si l'indice NDSI dépasse 0,40 et la réflectance rouge 0,20. Entre ces seuils et ceux des versants à l'ombre (0,15 et 0,04, Gascoin et al. 2019), la réponse dépend du seuil : inconnu. Nuage et 60 m autour, ombre, eau, forêt : inconnu
- **Licence** : accès libre, mention « données Copernicus Sentinel modifiées »
- **Mesure** : 181 sorties d'été datées, `backend/bench/results/snow_image.json`. Avec l'image, 98,2 % de la neige rapportée est signalée (97,6 % avec la règle seule). Ces taux prouvent peu de chose en été : ces sorties montent haut, un seuil fixe à 2 000 m ferait aussi bien

Hors du rectangle de l'édition, rien n'est lu : la règle par mois reste seule.

## OSM PBF

Un seul extrait daté sert aux tuiles de Valhalla et aux couches sentiers, obstacles et falaises du raster.

- **Produit** : extrait PBF Geofabrik, `alps-261223.osm.pbf` (2,35 Go)
- **Couverture** : Arc alpin complet FR/IT/CH/AT/SI/DE (~4E-17.5E, ~43N-49N)
- **Acces** : https://download.geofabrik.de/europe/alps/ (les extraits du jour n'y restent que quelques jours)
- **Licence** : ODbL (OpenStreetMap)

`build_osm.py` filtre l'extrait avec osmium-tool, le découpe, et écrit aussi la liste des via ferrata que le
profil sans escalade écarte de l'itinéraire principal. Sans cette liste le calcul marche mais renvoie
l'avertissement `profile_check_incomplete`. osmium ne sert qu'à ce script, pas dans l'image Docker.

### Changer de PBF

1. Télécharger le nouvel extrait daté et lancer `build_osm.py` dessus (nouvelle version de l'édition)
2. Arrêter Valhalla, vider son dossier (`ALPINEROUTE_VALHALLA_HOST_DIR`), y poser le même `.osm.pbf`
3. `ALPINEROUTE_VALHALLA_THREADS` au nombre de cœurs dans `.env`, puis `docker compose up -d valhalla` : tuiles des Alpes construites en une trentaine de minutes. Retirer la ligne ensuite et relancer : 4 fils suffisent pour servir et prennent trois fois moins de mémoire
4. Supprimer le sous-dossier `valhalla_tiles/` : seul `valhalla_tiles.tar` est lu ensuite
5. Mettre à jour l'URL par défaut dans `docker-compose.yml`, et `VALHALLA_COVERAGE_BBOX` si la zone change

## Nominatim (geocoding)

Recherche de lieux par nom dans les champs départ/arrivée du frontend.

- **Service** : API Nominatim publique (OpenStreetMap)
- **Usage** : une requête à la validation (Entrée), passée par le backend (`GET /geocode`) avec le User-Agent du projet, 1 requête/s pour toute l'appli et un cache de 128 recherches
- **Licence** : ODbL (OpenStreetMap)

## Traces GPX alpinisme

Traces de courses d'alpinisme indexées localement pour le graph overlay et l'affichage sur la carte.

- **Format** : fichiers GPX dans `data/gpx/`, indexés par `index.json`
- **Contenu** : routes completès et segments terrain avec cotation
- **Source** : traces personnelles

Voir [gpx-traces.md](gpx-traces.md) pour le format et l'ajout de traces.
