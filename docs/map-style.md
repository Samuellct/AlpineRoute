# Style de la carte

Couleurs et traits viennent de `frontend/src/design/tokens.json`. Après un changement : `npm run gen:tokens`, puis `npm run check:tokens` (joué par la CI).

## Traits de l'itinéraire

| ce que c'est | trait |
|---|---|
| sentier | trait plein bleu, liseré blanc |
| trace relevée sur le terrain (GPX) | longs tirets bleus, liseré blanc |
| via ferrata | tirets courts bleus, liseré blanc |
| hors sentier calculé, liaison entre deux sentiers | chevrons bleus sur fond blanc, dans le sens de la marche |
| trace dessinée, jamais relevée | double trait bleu |
| passage raide, 45 à 55° | bande large brun-orange, pointillé blanc au centre |
| passage raide, plus de 55° | bande large bordeaux, même pointillé |
| passage écarté | tirets gris, signe interdit au milieu |
| passage ouvert dans la fiche | halo orange |
| relief à 30 m, pente moins précise | halo gris |
| autre itinéraire | trait gris fin, noir quand on le survole dans la liste |

Un itinéraire hors du niveau choisi garde ces traits : la fiche le dit en toutes lettres.

## Pourquoi des chevrons

Un tracé calculé ne doit pas se lire comme un sentier. Légende du Plan IGN relue le 31/12/2026 ([image](https://data.geopf.fr/annexes/ressources/legendes/GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2-legend.png)) :

| motif | déjà pris par |
|---|---|
| tirets | sentier, piste cyclable, limites, cours d'eau temporaire (IGN) ; T4, T5 et sans cotation (fond OSM) |
| points | rue piétonne, clôture (IGN) ; T6 (fond OSM) |
| échelons serrés | escalier (IGN) ; via ferrata (fond OSM) |
| trait plein | chemin (IGN) ; T1 à T3 (fond OSM) |
| chevrons | rien |

Le trait plein de l'itinéraire se distingue par sa largeur et son liseré blanc.

## Écart entre les couleurs

L'écart est la plus petite distance CIE76 entre deux couleurs, en vision normale, en protanopie et en deutéranopie simulées (Machado et al., 2009). Le contrôle échoue sous 15. `node scripts/check-tokens.mjs --list` donne les paires les plus proches de chaque famille. Les quatre couleurs des pentes sont celles de l'IGN et ne se changent pas ici.

La simulation ne remplace pas l'avis d'une personne daltonienne.

## Police et pictogrammes

Hanken Grotesk, sous-ensemble latin de 35 ko servi par l'app (`frontend/src/assets/fonts/`, licence OFL).

Les pictogrammes de `frontend/src/design/icons.json` viennent de bibliothèques libres, la source de chacun est dans le champ `source` :

| bibliothèque | licence |
|---|---|
| Phosphor, Tabler | MIT |
| Lucide | ISC |
| Material Design Icons | Apache 2.0 |
| Maki | CC0 |
| Font Awesome Free (flocon) | CC BY 4.0 |
| Game-icons (grimpeur) | CC BY 3.0 |

Seul le symbole de col du fond de carte est dessiné dans le code.
