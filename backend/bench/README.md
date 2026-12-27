# Banc de référence

Compare les itinéraires calculés par l'app à des traces humaines réelles, couple par couple.

| fichier | rôle |
|---|---|
| `refset/couples.json` | manifeste des couples : départ, arrivée, classe, source, licence ; aucune géométrie |
| `run_refset.py` | calcule les couples du cœur avec l'app et écrit `results/latest.json` (chiffres seulement) |
| `judge.py` | compare `latest.json` à `baseline.json`, publie le tableau ; lancé par la CI |
| `calibrate.py` | cale les vitesses du modèle sur les traces horodatées, écrit `results/calibration.json` (valeurs et intervalles) |
| `metrics.py` | Fréchet, précision et rappel à 60 m, invariants I1 à I7 |

Les traces restent hors du dépôt (licences camptocamp CC BY-NC-ND, VisuGPX sans licence) :
`ALPINEROUTE_REFSET_DIR`, par défaut `~/Documents/AlpineRoute-hors-depot/refset`. Les couples tirés
des traces de l'auteur sont dans `couples_prives.json` du même dossier, fusionné au lancement ; les
résultats n'en gardent que l'identifiant et les chiffres.

## Relancer

```powershell
docker start alpineroute-bench-valhalla
cd backend
$env:ALPINEROUTE_VALHALLA_URL = "http://localhost:8012"
conda run -n alpineroute python -m bench.run_refset             # mesure
conda run -n alpineroute python -m bench.judge                  # verdict local
conda run -n alpineroute python -m bench.run_refset --baseline  # nouvelle référence, après accord
```

La CI échoue si le code de calcul (`pipeline.py`, `config.py`, `routing/`, `cost/`, `dem/`,
`alpine/`) a changé depuis la dernière mesure : relancer le banc et commiter `latest.json`.

Sentiers, obstacles et relief viennent de l'édition de données locale (`ALPINEROUTE_EDITION_DIR`),
dont l'empreinte est notée dans `meta.edition` des résultats. Sans édition, ces couches sortent dégradées.

Profil par classe : randonnée T4 sans glacier, alpinisme T6 avec glacier, sans escalade.
Un couple passe si précision et rappel à 60 m valent au moins 0,8.

## Calibration

`python -m bench.calibrate` (30 s) découpe les traces listées dans `traces_horodatees.json` (dossier des
traces, hors dépôt) en tronçons de 50 m et donne chaque réglage avec un intervalle à 95 %, tiré par trace. Un test vérifie que
les valeurs en place dans `config.py` sont celles du fichier et qu'une valeur hors intervalle porte une note.

`hors_sentier` dans les résultats du banc : part à plus de 30 m d'un sentier OSM, tracé calculé et trace réelle.

## Licences du jeu

Chaque couple porte `licence` et `publiable` dans `refset/couples.json`. Seul le jeu publiable peut
un jour sortir du PC (banc de confiance publié, calibration du produit).

| source | licence | publiable | usage |
|---|---|---|---|
| itinéraires de topo camptocamp | CC BY-SA 3.0 | oui | partage à l'identique, attribution camptocamp.org |
| sorties camptocamp | CC BY-NC-ND 3.0 | non | mesure interne seulement, aucune adaptation |
| VisuGPX | aucune trouvée | non | mesure interne seulement |
| traces GPS publiques OSM | non vérifiée | non | mesure interne seulement |
| traces COROS de l'auteur | accord de l'auteur, calibration seulement | non | hors produit, hors dépôt |

Ajouter des couples : `python -m bench.refset_tools c2c` (topos CC BY-SA, départ et arrivée en
France) ou `python -m bench.refset_tools coros` (FIT de `ALPINEROUTE_COROS_DIR`).
