# Tests

## Lancer les tests

```bash
cd backend
conda run -n alpineroute pytest            # unit + integration, sans reseau
conda run -n alpineroute pytest tests/contract -m network   # vraies sources (sonde du lundi)
```

Aucun test ordinaire ne touche le réseau : le `conftest.py` n'autorise que localhost
(pytest-socket), une connexion vers IGN ou Copernicus non simulée fait échouer le test.
Les pannes de source se simulent avec `httpx.MockTransport` (`_synth.mock_client_factory`).
L'édition de données du PC n'est jamais lue (fixture `edition_dir`).

## Structure

| Dossier | Contenu |
|---------|---------|
| `unit/` | un module à la fois (coût, terrain, MNT, Valhalla, GPX, cache, pannes simulées) |
| `integration/` | pipeline complet et API, toutes les sources simulées |
| `contract/` | contrats des sources réelles (marqueur `network`, désélectionné par défaut) |
| `fixtures/` | réponses enregistrées (WFS métadonnées Lidar HD) |
| `conftest.py` | garde réseau, cache de coût coupé, base SQLite temporaire, MNT synthétiques |
| `_synth.py` | MNT synthétique, patchs du pipeline, transports simulés |

Le benchmark de charge sur grilles synthétiques est un script : `python scripts/bench_load.py`.
