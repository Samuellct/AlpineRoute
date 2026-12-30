# Traces GPX alpinisme

Système d'indexation de traces GPX pour le graphe overlay et l'affichage sur la carte. Les traces servent à la fois de couche visuelle et de réseau topologique pour le routage hybride.

## Structure

```
data/gpx/
  index.json            # index de toutes les traces
  mont-blanc/           # dossiers par massif
    cosmiques.gpx
    ...
  grand-paradis/
    ...
  segments/             # segments terrain
    montenvers_mer_de_glace.gpx
    ...
```

## Format index.json

L'index est une liste d'entrées JSON. Deux types :

### Route (course complète)

```json
{
    "type": "route",
    "gpx_file": "mont-blanc/cosmiques.gpx",
    "massif": "Mont-Blanc",
    "summit": "Aiguille du Midi",
    "voie": "Arête des Cosmiques",
    "grade": "AD",
    "notes": "optionnel",
    "activity": "alpinism",
    "season": "summer",
    "origin": "drawn",
    "author": "Samuellct",
    "added": "2026-03-13",
    "source": "créé avec calculitineraires.fr",
    "license": "CC-BY-SA-4.0"
}
```

### Segment (connexion locale)

```json
{
    "type": "segment",
    "gpx_file": "segments/montenvers_mer_de_glace.gpx",
    "start_name": "Montenvers (gare)",
    "end_name": "Mer de Glace (pied des échelles)",
    "segment_type": "via_ferrata",
    "grade": "K2",
    "trail_cost": 0.5,
    "notes": "optionnel",
    "activity": "alpinism",
    "season": "summer",
    "origin": "drawn",
    "author": "Samuellct",
    "added": "2026-03-13",
    "source": "créé avec calculitineraires.fr",
    "license": "CC-BY-SA-4.0"
}
```

### Contrôle à l'import

Quatre champs sont obligatoires pour toute trace, sinon elle est refusée :

| champ | valeurs |
|---|---|
| `activity` | `hiking` ou `alpinism` ; `ski` est refusé, le calcul se fait à pied |
| `season` | `summer` ; `winter` est refusé, le calcul suppose un terrain sans neige |
| `grade` | T1 à T6, cotation alpine, ou K1 à K6 pour un segment `via_ferrata` |
| `origin` | `recorded` (relevée au GPS) ou `drawn` (dessinée sur une carte) |

Un fichier peut contenir une trace ou une route (`<rte>`). Il est coupé là où il manque des points : entre deux segments GPX à plus de 30 m l'un de l'autre, et à chaque saut de plus de 200 m dans une trace relevée. Une trace dessinée garde ses longs traits droits. Une extrémité à plus de 12 m et moins de 50 m d'une autre trace est annoncée, elle n'est pas raccordée.

La partie d'un itinéraire qui suit une trace dessinée sur 50 m ou plus est en pointillé sur la carte, avec une alerte reprise dans le GPX exporté.

En randonnée, une trace de cotation alpine n'est jamais dans le profil. L'accès à une via ferrata dépend de l'escalade du profil, pas de sa cotation K.

### Origine et licence

Quatre champs obligatoires pour chaque trace : `author`, `added` (date d'ajout au dépôt, `AAAA-MM-JJ`), `source` et `license`. Un test refuse une entrée incomplète et un fichier GPX absent de l'index. Les traces du dépôt sont sous [CC BY-SA 4.0](../data/gpx/LICENSE), distincte de la licence MIT du code : ne pas ajouter ici une trace d'une autre origine sans l'accord de son auteur.

### Coût

Le `trail_cost` est le multiplicateur appliqué sur la surface de cout (même échelle que les sentiers OSM), entre 0,5 et 0,95. Une valeur hors de ces bornes y est ramenée, et l'import le dit. Une course (`route`) vaut toujours 0,5. Sur glacier, l'évitement du glacier s'y ajoute.

## Réseau des traces

Chaque trace est simplifiée à 1 m près. Deux traces qui se croisent partagent un nœud, et une extrémité à moins de 12 m d'une autre trace y est raccordée. Chaque tronçon porte une durée de marche dans chaque sens, calculée sur le relief de l'édition (altitude GPS sinon).

On entre dans une trace, ou on en sort, à trois sortes d'endroits :

- là où un sentier OSM la croise, un point tous les 100 m au plus. Ces points viennent de la couche des sentiers, sans rien demander à Valhalla ;
- à pied, depuis un départ ou une arrivée à moins de 1 km, y compris au milieu de la trace ;
- à ses bouts, accrochés au réseau à 350 m au plus.

L'entrée et la sortie sont choisies ensemble, par durée totale. Les trois meilleures paires au plus sont refaites en entier. Une trace qui prendrait déjà plus de 2 fois la durée du réseau n'est pas essayée. Elle est ensuite comparée au réseau et au hors sentier, voir [architecture](architecture.md).

## Ajouter une trace

1. Placer le fichier `.gpx` dans le bon sous-dossier de `data/gpx/`
2. Ajouter l'entrée dans `index.json`
3. Recharger l'index : `POST /admin/reload-index`
4. Lire `messages` dans la réponse : traces refusées, coupées ou non raccordées, et pourquoi

Le reload recalcule les stats (distance, D+), extrait le GeoJSON et synchronise la base SQLite. Le graph GPX est reconstruit.

## Cotations supportées

Echelle IFAS (International French Adjectival System) :

F, F+, PD-, PD, PD+, AD-, AD, AD+, D-, D, D+, TD-, TD, TD+, ED-, ED, ED+, ABO-, ABO, ABO+

## Traces privées

`ALPINEROUTE_LOCAL_GPX_DIR` désigne un second dossier, hors du dépôt, avec son propre `index.json` au même format. Ses traces s'ajoutent à la bibliothèque de ce PC sous le préfixe `local/`. Le banc de référence les ignore.
