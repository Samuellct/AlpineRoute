# Banc de référence

Compare les itinéraires calculés par l'app à des traces humaines réelles, couple par couple.

| fichier | rôle |
|---|---|
| `refset/couples.json` | manifeste des couples : départ, arrivée, classe, source, licence ; aucune géométrie |
| `run_refset.py` | calcule les couples du cœur avec l'app et écrit `results/latest.json` (chiffres seulement) |
| `judge.py` | compare `latest.json` à `baseline.json`, publie le tableau ; lancé par la CI |
| `metrics.py` | Fréchet, précision et rappel à 60 m, invariants I1 à I7 |

Les traces restent hors du dépôt (licences camptocamp CC BY-NC-ND, VisuGPX sans licence) :
`ALPINEROUTE_REFSET_DIR`, par défaut `~/Documents/AlpineRoute-hors-depot/refset`.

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

Overpass est coupé par défaut (l'instance publique refuse les scripts) : les couches sentiers et
obstacles sortent dégradées, comme dans l'app aujourd'hui. `--overpass` pour l'interroger.

Profil par classe : randonnée T4 sans glacier, alpinisme T6 avec glacier, sans escalade.
Un couple passe si précision et rappel à 60 m valent au moins 0,8.
