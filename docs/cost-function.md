# Fonction de coût

## Modèle

Le coût d'un pas est un temps de marche, en secondes :

$$t = d \cdot a(\theta) \cdot c$$

- $d$ : longueur horizontale du pas (m)
- $a(\theta)$ : allure relative pour la pente de marche $\theta$, signée dans le sens du déplacement (1 à plat)
- $c$ : allure à plat des cellules traversées (s/m), la surface de coût

Monter, descendre et traverser un même versant n'ont donc pas le même coût, et les lacets apparaissent d'eux-mêmes. Un obstacle a un coût infini.

Source : `backend/alpineroute/cost/surface.py` (surface), `backend/alpineroute/routing/engine.py` (pente de marche)

## Allure

Modèle de Wood et al. (2023), pentes en degrés :

$$v = \exp(1{,}58 - k\varphi - 0{,}00965\,\theta - 0{,}00187\,\theta^2) \quad \text{(km/h)}$$

$\varphi$ est la pente du versant, qui ralentit même en traversée : $k$ = 0,00731 hors sentier, 0,00389 sur sentier. Elle se calcule sur le MNT lissé à 2 m (`SLOPE_SMOOTH_M`) : à 1 m brut, chaque bloc devient une paroi.

Au-delà de 20° de pente de marche, l'allure est plafonnée à 600 m/h de vitesse verticale : le modèle s'effondre (cinq fois trop lent à 40°) alors que les traces du massif gardent 600 à 830 m/h, en montée comme en descente. Peu de tronçons (une dizaine par classe au-delà de 30°).

Sur les traces horodatées du massif, le rapport médian entre durée réelle et durée du modèle est de 0,99 sur sentier (0,85 avec Tobler).

La durée affichée d'un itinéraire reste calculée avec Tobler (1993).

## Rugosité

$$f = 1 + 1{,}5 \cdot r$$

$r$ est la moyenne de $|z - \bar{z}|$ sur un disque de 2 m de rayon ($\bar{z}$ étant la moyenne du même disque), en mètres. Elle est nulle sur un versant lisse, quelle que soit sa pente. Elle se calcule à 1 m puis se moyenne à la maille du calcul.

La forme vient de STRIDE (Campbell et al. 2024), dont le coefficient publié est 16,5. Sur 457 tronçons réels hors sentier du massif, l'ajustement donne 1,5 (0 à 9 selon les traces retenues) et 16,5 double l'erreur.

## Préférences bornées

Choix d'auteur, pas des mesures. Aucune ne dépasse un facteur 2.

| Terrain | Facteur |
|---------|---------|
| Herbe, minéral | 1 |
| Lande, forêt ouverte | 1,6 |
| Forêt fermée, bâti | 2 |
| Glacier (profil qui l'autorise) | 2, sans effet du sol |
| Ruisseau hors pont | 2 |

Source : `LANDCOVER_MULTIPLIERS`, `GLACIER_AVOIDANCE`, `STREAM_CROSSING_PENALTY` dans `config.py`

## Sentiers OSM

Sur un sentier connu, seules comptent la pente et la classe : ni rugosité, ni sol, ni glacier. Le facteur est `TRAIL_PREFERENCE` (0,85) divisé par la vitesse relative de la classe.

| Classe | Vitesse relative | Largeur |
|--------|------------------|---------|
| Route, piste, sentier jusqu'à T2 ou sans cotation | 1 | 3 m de part et d'autre |
| T3 | 0,97 | 3 m |
| T4 | 0,95 | 5 m |
| T5 | 0,92 | 5 m |
| T6 | 0,9 | 5 m |

Les vitesses par classe sont provisoires. Les segments enregistrés suivent la même borne (`TRAIL_COST_RANGE`).

## Pentes fermées par le profil

Hors sentier, une pente au-delà de la limite du profil est un mur. Un sentier connu reste ouvert, ainsi que 30 m autour du départ et de l'arrivée. Ces valeurs sont des choix d'auteur.

| Profil | Libre jusqu'à | Passages courts jusqu'à |
|--------|---------------|-------------------------|
| Randonnée, T1 à T3 | 30° | aucun |
| Randonnée, T4 | 40° | aucun |
| Randonnée, T5 et T6 | 45° | aucun |
| Randonnée avec escalade | 45° | 60° |
| Alpinisme | 55° | 75° |

Un passage est court si la zone raide fait au plus 40 m d'épaisseur ; le tracé peut y rester plus longtemps s'il la longe. Au-delà de 45°, chaque passage est listé dans `steep_passages` (position, longueur, pente maximale, sur sentier ou non) et signalé.

Si rien ne passe dans le profil, la réponse a le statut `out_of_profile` : pas d'itinéraire principal, les tracés calculés avec les limites de l'alpinisme et glacier ouvert sont rendus en alternatives, avec `out_of_profile`.

Source : `backend/alpineroute/cost/steep.py`

## Barrières OSM

Les barrières sont des zones infranchissables ou pénalisées, lues dans l'édition de données (OSM, et BD TOPO pour les lacs).

- **Rivières** : buffer 5 m, infranchissables. Les ponts et les sentiers qui les traversent creent des ouvertures.
- **Ruisseaux** : buffer 2 m, penalite x2
- **Autoroutes et voies rapides** : infranchissables.
- **Falaises** (`natural=cliff`) et **lacs** : infranchissables, sauf là où passe un sentier connu.

## Limites

- **Pas de détection de crevasses** : le masque donne les contours glaciaires mais pas la structure interne.
- **Ensoleillement et altitude** : ils n'entrent pas dans le choix du tracé.
- **Calibration** : peu de traces hors sentier (19), aucune sur névé.

## Références

- Wood A. et al. (2023), PLOS ONE 18:e0295848
- Campbell M.J. et al. (2024), Scientific Reports 14:21393
- Tobler W. (1993), NCGIA Technical Report 93-1
