# Reference API

## Démarrage

```bash
conda activate alpineroute
cd backend
uvicorn alpineroute.api.main:app --reload --port 8000
```

La doc OpenAPI interactive est disponible sur `http://localhost:8000/docs`.

## Base URL

```
http://localhost:8000
```

## Endpoints

### GET /health

Verifie que le serveur est up.

**Réponse** :
```json
{
  "status": "ok"
}
```

**Exemple** :
```bash
curl http://localhost:8000/health
```

---

### GET /v1/geocode

Recherche de lieu (Nominatim, pays alpins, 5 résultats). Une requête par seconde au plus vers Nominatim pour tout le serveur, réponses gardées en cache.

**Paramètres** : `q` (3 à 200 caractères, sinon 422).

**Réponse** :
```json
{
  "results": [
    {"display_name": "Chamonix-Mont-Blanc, Haute-Savoie, ...", "lat": "45.92", "lon": "6.87"}
  ]
}
```

Nominatim en panne : 502, `{"detail": "...", "code": "geocode_unavailable"}`.

---

### POST /v1/calculate

Calcul de route synchrone. Bloquant, renvoie le resultat directement.

**Body** :
```json
{
  "start_lat": 45.8786,
  "start_lon": 6.8875,
  "end_lat": 45.8527,
  "end_lon": 6.8943,
  "month": 7,
  "acclimatized": true,
  "n_alternatives": 2,
  "save": true,
  "name": "Requin - Midi"
}
```

**Réponse** :
```json
{
  "status": "ok",
  "route": {
    "type": "Feature",
    "geometry": {
      "type": "LineString",
      "coordinates": [[6.8875, 45.8786, 3532.1], ...]
    },
    "properties": {
      "rank": 1,
      "distance_km": 4.52,
      "dplus_m": 1203,
      "dminus_m": 487,
      "glacier_pct": 34.5,
      "cost_total": 9823.5,
      "n_points": 4520,
      "resolution_m": 1.0
    }
  },
  "strategy": "hybrid",
  "valhalla_available": true,
  "layers_used": ["dem", "worldcover", "glacier", "osm"],
  "computation_time_s": 120.3,
  "saved_route_id": 42,
  "routes": [...],
  "n_routes": 3
}
```

Les champs `routes`, `n_routes` sont présents dès qu'il y a plus d'un itinéraire : variantes demandées, course connue ou alternative hors profil. Une course connue non retenue porte son nom dans `properties.variant_name`.

Chaque itinéraire porte aussi, quand le calcul le permet :

```json
"duration": {"activity": "hiking", "moving_h": 4.0, "p25_h": 4.2, "p50_h": 4.8, "p75_h": 6.4, "p90_h": 8.8},
"daylight": {"month": 7, "sunrise_h": 5.95, "sunset_h": 21.35},
"sun": {"slot_h": 0.5, "segments": [{"from_km": 0.0, "to_km": 0.1, "at": 0.012, "sun": [0.0, "..."]}]}
```

- `duration` : heures écoulées, pauses comprises (`moving_h` : marche seule). L'activité vient de `profile.activity`,
  et `acclimatized: false` allonge `p75_h` et `p90_h` en altitude.
- `daylight` : lever et coucher en heure locale, horizon dégagé, le 15 du mois demandé.
- `sun` : par tronçon de 100 m, `at` est la part de la durée écoulée à mi-tronçon, et `sun` l'ensoleillement direct
  (0 à 1) par demi-heure locale depuis minuit, 48 valeurs. `null` hors de l'édition de données.

`rank` est la place dans la liste, 1 pour le premier. Il ne dit rien du terrain.
`dplus_m` et `dminus_m` ignorent les variations de moins de 5 m.

`decision` dit quelle branche a été prise et pourquoi : `branch` (`network`, `raster`, `hybrid`, `hybrid_bridge`,
`gpx_hybrid`, `out_of_profile`), `reason` (dernier repli, `direct` sans repli) et `fallbacks`,
la liste des replis dans l'ordre (`from`, `to`, `reason`). Raisons : `valhalla_down`, `valhalla_error`,
`out_of_coverage`, `detour`, `ghost`, `snap_far`, `no_route`, `no_route_in_profile`, `gpx_entry_far`, `gpx_exit_far`,
`no_egress`, `no_approach`, `no_bridge`, `long_access` (raccord long, le hors sentier est essayé aussi),
`faster_than_raster`, `no_raster` et `network_faster` (retour au réseau après comparaison des durées), `gpx_out_of_profile` (trace GPX mise
de côté) et `control` (tracé écarté au contrôle final).

```json
"decision": {"branch": "raster", "reason": "no_bridge", "fallbacks": [
  {"from": "network", "to": "raster", "reason": "detour"},
  {"from": "hybrid_bridge", "to": "raster", "reason": "no_bridge"}]}
```

Un itinéraire réseau est comparé au hors sentier, en durée, quand il dépasse 2,5 fois la distance à vol d'oiseau
(au-delà de 500 m). Sans relief sur place, il est écarté au-delà de 3 fois.

`access_not_traced` : un point est à plus de 25 m du sentier, cette partie n'est pas tracée.

Hors sentier plus raide que le profil, raccords compris : toujours signalé par `beyond_profile`, et mesuré dans
`properties.too_steep` (`length_m`, `longest_m`, `max_deg`). L'itinéraire passe hors profil au-delà de 20 m d'affilée
(40 m si le profil admet des ressauts, ou la longueur d'un ressaut de la hauteur demandée), ou de 5 m à plus de 60° en randonnée.

Contrôle du profil : chaque tracé fini est relu contre les glaciers, la cotation, la via ferrata et la pente, quel que
soit le moyen qui l'a produit. Un tracé hors profil n'est jamais dans `route` ; il reste dans `routes`, avec
`properties.out_of_profile` (`reason` : `grade`, `via_ferrata`, `glacier`, `slope`, `zone`, `unverified_slope`, `protected`, et `km`). Sans aucun tracé dans le
profil, `status` vaut `out_of_profile` et `route` est nul. Une cotation alpine (F, PD...) est hors profil en randonnée.
Le glacier ne compte pas à moins de 30 m du départ et de l'arrivée, ni sous 20 m au total.
`properties.glacier_pct` est la part de la géométrie finale à l'intérieur des contours, nulle (`null`) s'ils manquent. Au-delà de 20 m, `glacier_km` donne la longueur et `glacier_years` la plus ancienne et la plus récente année des contours traversés.
`properties.steep_passages` liste les passages à plus de 45° : `from_km`, `to_km`, `length_m`, `max_deg`, `on_trail`, `very_steep` (parties à plus de 55°, `[[de, à], ...]` en km) et `heights_m` (dénivelé de chacune, en m).

Quand rien ne passe, l'erreur `no_route` (422) nomme le premier obstacle et son kilomètre dans `detail`, s'il est connu.

`properties.drawn_km` et `drawn_spans` (`[[de, à], ...]` en km) donnent les parties qui suivent une trace dessinée et non relevée, signalées par `drawn_trace`.

`properties.ungraded_km` compte les sentiers sans cotation dans OSM : permis, signalés par `ungraded_trail` à partir de
100 m. Une zone `forbidden` ferme le passage à tous les moyens ; `user_zone` nomme les autres zones traversées.
`profile_check_incomplete` dit ce qui n'a pas pu être contrôlé.

Hors sentier sur relief à 30 m (hors de France), ou dans un espace où ce profil n'a pas le droit de quitter les sentiers :
toléré et signalé jusqu'à 100 m au total, alternative seulement au-delà, avec les motifs `unverified_slope` et `protected`.
`properties.unverified_km` et `coarse_km` donnent la longueur hors sentier et la longueur totale sur ce relief
(`coarse_relief`), `protected_areas` les espaces traversés hors sentier, avec la règle, le texte, sa date et son lien
(`protected_area`). Le repli `no_verified_route` dit que rien ne passait sans ce terrain.

`degraded_layers` liste ce qui a manqué au calcul (`layer_unavailable`), `relief` compris quand une dalle n'est pas venue.
`avalanche_bulletin` : page du bulletin de Météo-France, de novembre à mai sur terrain enneigé.
`relief_incomplete` : l'IGN n'a pas toutes les dalles de la zone. `trails_unknown` : pas de couche de sentiers, durée comptée hors sentier.
`protected_unknown` : tracé hors du périmètre des espaces protégés connus, longueur dans `properties.protected_unknown_km`.
`elevation_unknown` : altitude inconnue sur une partie du tracé, comptée à plat. `data_mismatch` : sentiers et moteur
tirés de deux extraits OSM différents.

`snow_image` : ce que vaut l'image satellite du jour demandé, ou pourquoi il n'y en a pas. `properties.snow_image` en donne
les jours et la longueur enneigée, sans neige et masquée (`snow_m`, `bare_m`, `unknown_m`).

`snow_possible` : le mois et l'altitude, ou l'image, rendent la neige probable sur la longueur indiquée. Seuils `SNOW_LIKELY_ABOVE_M`,
calés sur des sorties datées du massif (`backend/bench/results/snow.json`). `properties.warnings` porte les avertissements propres à chaque tracé ; ceux du premier
sont aussi dans `warnings`. Ils sont enregistrés avec l'itinéraire, rendus par `GET /v1/routes/{id}` et écrits dans le GPX,
où un tracé hors profil porte « HORS PROFIL » et son motif dans le nom et la description.

#### Tronçons

`properties.segments` décrit la ligne du départ à l'arrivée, sans trou. Un changement de moins de 20 m rejoint le tronçon
voisin.

| Champ | Sens |
|-------|------|
| `from_km`, `to_km`, `length_m` | position le long du tracé |
| `kind` | `trail`, `gpx` (trace de la bibliothèque), `via_ferrata`, `offtrail` |
| `source` | `osm`, `library`, `computed`, `provided` (ligne fournie) |
| `grade` | T1 à T6, K1 à K6, F à ED ; `null` : cotation inconnue |
| `max_slope_deg` | `null` si le relief est à 30 m ou manque |
| `beyond_profile_m` | mètres au-delà de la pente du profil, hors sentier |
| `glacier`, `glacier_years` | `null` : contours indisponibles |
| `relief` | `lidar_1m`, `copernicus_30m`, `none` ; `relief_edge` au bord d'un vide |
| `objective_hazards` | toujours `not_assessed` : l'application n'évalue ni les chutes de pierres, ni les crevasses, ni les avalanches |
| `snow_likely` | règle par altitude et par mois, complétée par la neige vue sur l'image |
| `snow_seen`, `snow_day` | `snow`, `bare` ou `unknown`, et le jour de l'image. Absents sans `date` ni image |
| `observed`, `trace` | date de l'observation (`null` : inconnue), trace suivie |

`validity`, dans la réponse et dans chaque itinéraire enregistré, dit sur quoi tout repose : profil, mois, édition des
données, dates du relief, des sentiers et des contours glaciaires, source d'altitude.

**Erreurs** :
- 400 : coordonnées hors zone valide, résolution invalide, paramètres incohérents
- 429 : file de calcul pleine (`code: busy`), réessayer plus tard
- 502 : échec de téléchargement Lidar (timeout réseau, dalle IGN manquante)
- 500 : erreur de calcul (grille trop grande)

Les calculs passent par une file bornée, commune à tous les calculs :
`ALPINEROUTE_JOB_WORKERS` calculs en parallèle (2 par défaut), `ALPINEROUTE_JOB_QUEUE` en attente (4).

**Exemple** :
```bash
curl -X POST http://localhost:8000/v1/calculate \
  -H "Content-Type: application/json" \
  -d '{"start_lat": 45.8786, "start_lon": 6.8875, "end_lat": 45.8527, "end_lon": 6.8943}'
```

---

### POST /v1/jobs

Lance un calcul asynchrone. Retourne immediatement un `job_id` pour suivre la progression via SSE.

**Body** : identique à `/v1/calculate`. Réponse 202.

**Réponse** :
```json
{
  "job_id": "3f2a9c1e0b7d4e5f8a6b2c1d0e9f8a7b"
}
```

Identifiant de 128 bits. Le job et son résultat sont gardés `ALPINEROUTE_JOB_TTL_S` secondes après la
fin (900 par défaut), puis purgés. 429 si la file est pleine.

**Exemple** :
```bash
curl -X POST http://localhost:8000/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{"start_lat": 45.8786, "start_lon": 6.8875, "end_lat": 45.8527, "end_lon": 6.8943}'
```

---

### GET /v1/jobs/{job_id}

État d'un calcul, sans flux continu : `status` (`queued`, `running`, `completed`, `error`, `cancelled`), `progress`, `step`,
`message`, `seq`, puis `result` ou `code`. 404 (`job_not_found`) si le calcul est inconnu ou expiré.

---

### DELETE /v1/jobs/{job_id}

Annule et rend l'état. Un calcul en attente libère sa place aussitôt, un calcul en cours à sa prochaine lecture de relief
ou demande au moteur (2,5 s au plus, mesuré). Sans effet sur un calcul fini.

---

### GET /v1/jobs/{job_id}/events

Flux SSE : le même objet que `GET /v1/jobs/{job_id}`, à chaque changement, jusqu'à la fin. L'`id` d'un message est son `seq`.

```
id: 7
data: {"status": "running", "progress": 45, "step": "pathfinding", "message": "pathfinding (45%)", "seq": 7}
```

Chaque message porte tout l'état : après une coupure, le premier reçu suffit. `Last-Event-ID` évite de relire le dernier.
Un client qui envoie un en-tête d'autorisation lit le flux avec `fetch`, `EventSource` ne sait pas en envoyer.
Le flux n'est jamais compressé, les réponses JSON le sont. Calcul inconnu : `event: error`, avec `code` et `detail`.

---

### POST /v1/evaluate

Relit une ligne fournie sans la recalculer : tronçons, motifs hors profil, durée, avertissements.

**Body** : `gpx` (contenu du fichier) ou `line` (LineString GeoJSON), l'un des deux ; `month`, `date`, `conditions`, `profile`, `acclimatized`,
et `observed`, la date du relevé de `line`. Pour un GPX, elle vient des horodatages.

**Réponse** : `routes` (une par segment du fichier, géométrie inchangée), `validity`, `degraded_layers`.

**Erreurs** : 422 (`invalid_line`) si le fichier est illisible ou hors zone.

---

### POST /v1/export/gpx

Fichier GPX d'un itinéraire reçu du serveur, enregistré ou non, même si le calcul a expiré.

**Body** : `route` (l'itinéraire tel que reçu), `name`, `warnings` (ceux du calcul entier), `stale` (réglages modifiés depuis).

Un `trkseg` par tronçon. GPX 1.1 n'y prévoit ni nom ni type : ils sont dans ses `extensions` (`name`, `type`, `source`,
`grade`, `hazards`, `snow`, espace de noms `urn:alpineroute:gpx:1`), et la liste des tronçons est redite dans la
description. Elle commence par « Dangers non évalués » et la phrase validée avec le niveau, puis donne le profil, les avertissements, les dates des données et les crédits. Une partie non tracée reste absente.

---

### GET /v1/routes

Liste les routes sauvegardes, avec filtres optionnels.

**Query params** :

| Param | Type | Description |
|-------|------|-------------|
| `lon_min`, `lat_min`, `lon_max`, `lat_max` | float | Bbox WGS84 |
| `date_from` | string | Date ISO min (ex: `2025-01-01`) |
| `date_to` | string | Date ISO max |
| `min_distance_m` | float | Distance minimale en m |
| `max_distance_m` | float | Distance maximale en m |
| `limit` | int | Nombre max de résultats (defaut 50, max 500) |
| `offset` | int | Offset pour pagination (defaut 0) |

**Réponse** :
```json
{
  "routes": [
    {
      "id": 1,
      "created_at": "2025-07-15T10:30:00Z",
      "name": "Requin - Midi",
      "start_lat": 45.8786,
      "start_lon": 6.8875,
      "end_lat": 45.8527,
      "end_lon": 6.8943,
      "distance_m": 4520.0,
      "dplus_m": 1203.0,
      "dminus_m": 487.0,
      "glacier_pct": 34.5,
      "cost_total": 9823.5,
      "computation_time_s": 120.3
    }
  ],
  "count": 1
}
```

**Exemple** :
```bash
curl "http://localhost:8000/v1/routes?limit=10&offset=0"
```

---

### GET /v1/routes/{route_id}

Récupère une route par ID, avec le GeoJSON complet.

**Réponse** : objet route complet (mêmes champs que la liste).

**Erreurs** : 404 si la route n'existe pas

**Exemple** :
```bash
curl http://localhost:8000/v1/routes/42
```

---

### DELETE /v1/routes/{route_id}

Supprime une route.

**Réponse** :
```json
{"status": "deleted", "id": 42}
```

**Erreurs** : 404 si la route n'existe pas.

---

### GET /v1/routes/{route_id}/gpx

Exporte une route au format GPX.

**Content-Type** : `application/gpx+xml`

Même contenu que `POST /v1/export/gpx`. Un itinéraire enregistré avant la 2.14 n'a pas de tronçons : un seul `trkseg`.

**Erreurs** :
- 404 : route inexistante ou sans GeoJSON

**Exemple** :
```bash
curl -o route_42.gpx http://localhost:8000/v1/routes/42/gpx
```

---

### GET /v1/zones

Liste les zones utilisateur.

**Query params** :

| Param | Type | Description |
|-------|------|-------------|
| `zone_type` | string | Filtre par type (`crevasse`, `serac`, `cornice`, `rockfall`, `forbidden`, `custom`) |
| `active_only` | bool | Si `true`, ne retourne que les zones actives (defaut `false`) |

**Réponse** :
```json
{
  "zones": [
    {
      "id": 1,
      "created_at": "2025-07-15T10:00:00Z",
      "name": "Crevasses Bossons",
      "zone_type": "crevasse",
      "cost_multiplier": 100.0,
      "geojson": {"type": "Polygon", "coordinates": [...]},
      "active": 1
    }
  ],
  "count": 1
}
```

---

### POST /v1/zones

Crée une nouvelle zone.

**Body** (JSON) :
```json
{
  "name": "Crevasses Bossons",
  "zone_type": "crevasse",
  "cost_multiplier": 100.0,
  "geojson": {
    "type": "Polygon",
    "coordinates": [[[6.85, 45.88], [6.86, 45.88], [6.86, 45.87], [6.85, 45.87], [6.85, 45.88]]]
  },
  "active": true
}
```

**Réponse** (201) :
```json
{"status": "created", "id": 5}
```

**Erreurs** : 422 si le body est invalide (zone_type inconnu, champs manquants).

---

### GET /v1/zones/{zone_id}

Récupère une zone par ID. Le champ `geojson` est parsé en objet (pas en string).

**Erreurs** : 404 si la zone n'existe pas.

---

### PUT /v1/zones/{zone_id}

Mise a jour partielle d'une zone.

**Body** (JSON) :
```json
{
  "name": "Crevasses Bossons (maj)",
  "cost_multiplier": 200.0
}
```

**Réponse** :
```json
{"status": "updated", "id": 5}
```

**Erreurs** :
- 400 : body vide
- 404 : zone inexistante

---

### DELETE /v1/zones/{zone_id}

Supprime une zone.

**Réponse** :
```json
{"status": "deleted", "id": 5}
```

**Erreurs** : 404 si la zone n'existe pas.

---

### GET /v1/map

Fichiers de la carte préparés avec l'édition : `basemap` (fond vectoriel OSM) et `relief` (raster-dem, codage `mapbox`, tuiles de
512 px). Un fichier absent n'est pas cité.

**Réponse** : `{"relief": {"url": "/v1/map/relief.pmtiles", "bounds": [5.3, 43.6, 8.0, 46.6], "fine_bounds": [...], "date": "2026-04-28", "sources": {...}, "licence": "...", "bytes": 423351418}}`.
`fine_bounds` : là où le fichier a sa pleine finesse (Lidar, courbes de niveau).

---

### GET /v1/map/{name}.pmtiles

Archive [PMTiles](https://docs.protomaps.com/pmtiles/) v3, lue par morceaux avec `Range` (réponse 206) ou en entier. 404 (`map_not_found`) si le fichier n'est pas fabriqué.

---

### GET /v1/glaciers

Retourne les contours glaciaires (BD TOPO en France, RGI 7.0 ailleurs) dans une bounding box.

**Query params** :

| Param | Type | Description |
|-------|------|-------------|
| `bbox` | string (requis) | `xmin,ymin,xmax,ymax` en WGS84 |

**Réponse** :
```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "geometry": {"type": "Polygon", "coordinates": [...]},
      "properties": {"glac_name": "Mer de Glace", "area_km2": 30.4}
    }
  ]
}
```

**Erreurs** :
- 400 : bbox invalide (format incorrect, valeurs hors limites)
- 500 : erreur interne

**Exemple** :
```bash
curl "http://localhost:8000/v1/glaciers?bbox=6.85,45.85,6.95,45.92"
```

---

### GET /v1/jobs/{job_id}/layers/{kind}

Calques de développement d'un calcul async : `kind` = `cost` (surface de coût, échelle log vert->rouge,
infranchissable en noir) ou `altitude` (MNT coloré). Servis seulement si le serveur tourne avec
`ALPINEROUTE_DEV_LAYERS=1` ; le résultat du job porte alors `job_id` et `dev_layers`.

**Réponse** : image PNG (RGBA, 500 px de côté au plus). Headers custom :
- `X-Bounds-South` / `X-Bounds-North` / `X-Bounds-West` / `X-Bounds-East` : emprise WGS84

**Erreurs** :
- 404 : mode dev coupé, job inconnu ou purgé, calcul sans raster (réseau seul)

**Exemple** :
```bash
curl -o cost.png http://localhost:8000/v1/jobs/3f2a9c1e0b7d4e5f8a6b2c1d0e9f8a7b/layers/cost
```

---

### POST /admin/invalidate-cache

Invalide le cache des surfaces de cout pre-calculees.

**Body** (optionnel) :
```json
{
  "xmin": 950000, "ymin": 6490000,
  "xmax": 960000, "ymax": 6500000
}
```

Si un body est fourni (bbox L93), seules les entrees dont la bbox intersecte sont supprimees. Sans body, tout le cache est vide.

**Reponse** :
```json
{"status": "ok", "invalidated": 3}
```

**Exemple** :
```bash
curl -X POST http://localhost:8000/admin/invalidate-cache
```

---

### GET /admin/cache-stats

Statistiques du cache des surfaces de cout.

**Reponse** :
```json
{
  "entries": 5,
  "total_size_mb": 234.7,
  "age_min_days": 0.1,
  "age_max_days": 12.3
}
```

**Exemple** :
```bash
curl http://localhost:8000/admin/cache-stats
```

---

### GET /v1/alpine-routes

Liste les traces alpinisme indexées.

**Query params** :

| Param | Type | Description |
|-------|------|-------------|
| `massif` | string | Filtre par massif |
| `summit` | string | Filtre par sommet |

**Reponse** :
```json
{
  "routes": [
    {
      "id": 1,
      "name": "Aiguille du Midi - Arête des Cosmiques",
      "summit": "Aiguille du Midi",
      "massif": "Mont-Blanc",
      "grade": "AD",
      "gpx_path": "mont-blanc/cosmiques.gpx"
    }
  ],
  "count": 1
}
```

---

### GET /v1/alpine-routes/geojson

Même filtres que `/alpine-routes`, retourne un FeatureCollection GeoJSON avec les traces en LineString.

---

### GET /v1/alpine-routes/summits

Sommets de la bibliothèque : `summit`, `massif`, `route_count`, `grades`.

---

### GET /v1/alpine-routes/{route_id}

Une trace, avec son GeoJSON. 404 (`alpine_route_not_found`) si elle n'existe pas.

---

### GET /v1/alpine-routes/{route_id}/gpx

Fichier d'origine de la trace. 404 (`gpx_file_missing`) s'il manque sur le disque.

---

### GET /v1/terrain-segments

Tronçons de terrain de la bibliothèque, sans leur tracé. Filtre `segment_type`.

---

### GET /v1/terrain-segments/geojson

Retourne les segments terrain (traces GPX rasterisees) en GeoJSON.

**Query params** :

| Param | Type | Description |
|-------|------|-------------|
| `segment_type` | string | Filtre par type de segment |

**Reponse** : FeatureCollection GeoJSON.

---

### GET /v1/library/geojson

Courses et liaisons ensemble, avec leur fiche : `kind`, `title`, `grade`, `origin` (`recorded` ou `drawn`), `source`, `author`, `added`, `notes`, `distance_m`, `dplus_m`. C'est le calque « Traces de courses » de la carte.

**Reponse** : FeatureCollection GeoJSON.

---

### POST /admin/reload-index

Recharge l'index des traces GPX depuis `data/gpx/index.json` et synchronise la base SQLite.

**Reponse** :
```json
{"status": "ok", "routes": 3, "segments": 2, "skipped": 0,
 "messages": [{"file": "a.gpx", "code": "missing", "refused": true, "message": "a.gpx : refusée, champ manquant (saison)."}],
 "gpx_graph": {"n_nodes": 1800, "n_edges": 3600, "n_components": 5, "traces": ["..."]}}
```

`messages` : traces refusées (`refused` vrai : `missing`, `value`, `ski`, `winter`, `file`, `entry`) ou modifiées (`cut`, `loose`, `cost`), voir [gpx-traces.md](gpx-traces.md).

---

## Modèles

### RouteRequest

| Champ | Type | Defaut | Description |
|-------|------|--------|-------------|
| `start_lat` | float | requis | Latitude du depart (WGS84, range 43-48) |
| `start_lon` | float | requis | Longitude du depart (WGS84, range 4-9) |
| `end_lat` | float | requis | Latitude de l'arrivee |
| `end_lon` | float | requis | Longitude de l'arrivee |
| `resolution` | float | null | Maille du calcul en m (0.5, 1, 2, 5, 10). Vide : 5 m sur toute la zone puis 1 ou 2 m autour du tracé, selon la mémoire. Une valeur trop fine pour la zone renvoie `grid_too_large` |
| `month` | int | 7 | Mois de la sortie (1-12), fixe la course du soleil et la neige probable, sans effet sur le tracé |
| `date` | date | null | Jour de la sortie, dans ce mois. Ajoute la neige vue par satellite si une image a 15 jours au plus |
| `conditions` | string | `unknown` | Terrain dit par le marcheur : `unknown`, `dry`, `snowy`. Change l'alerte neige, pas le tracé |
| `acclimatized` | bool | true | Faux : `p75_h` et `p90_h` allongés au-dessus de 2 500 m ; sans effet sur le tracé |
| `n_alternatives` | int | 2 | Nombre de routes alternatives (0-5) |
| `save` | bool | true | Sauvegarder automatiquement la route en DB |
| `name` | string | null | Nom optionnel pour la route |
| `profile` | object | T2, sans glacier ni escalade | `max_grade` (1-6), `glacier`, `climbing`, `activity` : `hiking` (défaut) ou `alpinism`. Fixe les pentes acceptées hors sentier, voir `cost-function.md` |

`profile` accepte aussi des réglages fins. Absents, les limites viennent de la cotation ou de l'activité. Hors bornes : 422.

| Champ | Bornes | Effet |
|-------|--------|-------|
| `max_slope_deg` | 20 à 45 en randonnée, 30 à 60 en alpinisme | pente libre hors sentier |
| `max_step_m` | 0 à 60 | hauteur des passages plus raides, si le profil en admet |
| `stay_on_trails` | booléen, faux | un chemin connu dans le profil passe toujours devant le hors sentier |
| `avoid_glacier` | booléen, vrai | faux : le glacier ne coûte pas plus cher. En alpinisme avec `glacier` seulement |
| `pace` | 0,7 à 1,5 | allure. Change les durées, pas le tracé ; au-dessus de 1, `p90_h` ne baisse pas |

### ZoneCreate

| Champ | Type | Defaut | Description |
|-------|------|--------|-------------|
| `name` | string | requis | Nom de la zone |
| `zone_type` | string | requis | Type parmi : `crevasse`, `serac`, `cornice`, `rockfall`, `forbidden`, `custom` |
| `cost_multiplier` | float | 100.0 | Multiplicateur de cout (1.0 = neutre, 1000 = quasi-interdit) |
| `geojson` | object | requis | GeoJSON Polygon ou MultiPolygon |
| `active` | bool | true | Zone active ou non |

### ZoneUpdate

| Champ | Type | Description |
|-------|------|-------------|
| `name` | string | Nouveau nom |
| `zone_type` | string | Nouveau type |
| `cost_multiplier` | float | Nouveau multiplicateur |
| `geojson` | object | Nouvelle geometrie |
| `active` | bool | Activer/desactiver |

## Notes

- Les coordonnees sont en WGS84 (EPSG:4326) en entrée/sortie. Le calcul interne se fait en Lambert-93.
- Le GeoJSON retourné contient des coordonnees 3D (lon, lat, élévation).
- Le contrat complet, champ par champ, est dans [openapi.json](openapi.json) : `python backend/scripts/export_openapi.py` le réécrit, un test échoue s'il ne correspond plus au code.
- Si la route dépasse 5000 points, elle est sous-echantillonnée coté serveur.
- La validation des inputs (lat/lon, résolutions autorisées, types de zone) est faite par Pydantic. Les erreurs de validation retournent un 422. Toute erreur a la même forme : `{"code": "invalid_input", "detail": "phrase affichable"}`. Le code est stable.
- Une écriture (POST, PUT, DELETE) venue d'une page d'une autre origine reçoit un 403 (`forbidden_origin`), un corps de plus de 1 Mo un 413 (`body_too_large`), un nom d'hôte inconnu un 400. Voir `ALPINEROUTE_CORS_ORIGINS` et `ALPINEROUTE_ALLOWED_HOSTS` dans [installation.md](installation.md).
- Une zone est un polygone ou un multipolygone en WGS84, longitude d'abord, 5000 sommets au plus, avec un multiplicateur entre 0 (exclu) et 10 000. `/v1/glaciers` accepte une emprise de 5 degrés de côté au plus.
- Nginx ne relaie pas `/admin` : ces adresses ne répondent que sur le port 8000 du PC.
