# Fonction de coût

Chaque valeur citée ici est relue dans `config.py` par `backend/scripts/check_cost_doc.py`, lancé par la CI. La colonne « origine » dit d'où elle vient :

- **publié** : repris tel quel d'une source, voir les références ;
- **mesuré** : calé sur des traces réelles horodatées du massif, intervalles dans `backend/bench/results/calibration.json` ;
- **choix** : décision d'auteur, sans source ni mesure qui la fixe.

## Modèle

Le coût d'un pas est un temps de marche, en secondes :

$$t = d \cdot a(\theta) \cdot c$$

- $d$ : longueur horizontale du pas (m)
- $a(\theta)$ : allure relative pour la pente de marche $\theta$, signée dans le sens du déplacement (1 à plat)
- $c$ : allure à plat des cellules traversées (s/m), la surface de coût

Monter, descendre et traverser un même versant n'ont donc pas le même coût. Un obstacle a un coût infini. Le mois, l'ensoleillement et l'altitude n'entrent pas dans ce coût.

Source : `backend/alpineroute/cost/surface.py` (surface), `backend/alpineroute/routing/engine.py` (pente de marche)

## Allure

Modèle de Wood et al. (2023), tableau 2, pentes en degrés :

$$v = \exp(1{,}58 - k\varphi - 0{,}00965\,\theta - 0{,}00187\,\theta^2) \quad \text{(km/h)}$$

$\varphi$ est la pente du versant, qui ralentit même en traversée. Elle se calcule sur le MNT lissé : à 1 m brut, chaque bloc devient une paroi.

L'article donne d'autres coefficients de $\theta$ sur chemin et sur route. Ceux du hors-chemin servent partout ici (choix) : le reste du modèle est calé avec eux.

Au-delà d'une certaine pente de marche, la formule s'effondre (cinq fois trop lente à 40°) alors que la vitesse verticale réelle se maintient. Elle est donc plafonnée à une vitesse verticale constante, plus rapide en descente.

| paramètre | valeur | unité | origine |
|---|---|---|---|
| `FLAT_SPEED_KMH` | 4,85 | km/h à plat, exp(1,58) | publié |
| `WALK_SLOPE` | 0,00965 | par degré | publié |
| `WALK_SLOPE_SQ` | 0,00187 | par degré² | publié |
| `HILLSLOPE_OFF_TRAIL` | 0,00731 | par degré de versant, hors sentier | publié |
| `HILLSLOPE_ON_TRAIL` | 0,00389 | par degré de versant, sur sentier | publié |
| `SLOPE_SMOOTH_M` | 2 | m, lissage du MNT avant la pente | choix |
| `STEEP_WALK_DEG` | 20 | degrés, début du plafond | choix |
| `VERTICAL_SPEED_UP_MH` | 600 | m/h en montée raide | mesuré, 542 à 701 |
| `VERTICAL_SPEED_DOWN_MH` | 750 | m/h en descente raide | mesuré, 671 à 795 |

## Rugosité

$$f = 1 + 1{,}5 \cdot r$$

$r$ est la moyenne de $|z - \bar{z}|$ sur un disque ($\bar{z}$ étant la moyenne du même disque), en mètres. Elle est nulle sur un versant lisse, quelle que soit sa pente. Elle se calcule à 1 m puis se moyenne à la maille du calcul.

La forme vient de STRIDE (Campbell et al. 2024), dont le coefficient publié est 16,5. Les traces réelles hors sentier ne permettent pas de mesurer le coefficient : la meilleure valeur est 0, l'intervalle va de 0 à 3,2, et la rugosité monte avec la pente, qui ralentit déjà. 1,5 est donc un choix, au milieu de cet intervalle.

| paramètre | valeur | unité | origine |
|---|---|---|---|
| `ROUGHNESS_RADIUS_M` | 2 | m, rayon du disque | publié |
| `ROUGHNESS_PER_M` | 1,5 | par mètre de rugosité | choix, non identifiable (0, intervalle 0 à 3,2) |

## Sol, glacier, ruisseaux

Facteurs appliqués hors sentier. Aucun ne dépasse 2.

| paramètre | valeur | unité | origine |
|---|---|---|---|
| `LANDCOVER_MULTIPLIERS.grass` | 1 | facteur | mesuré, 0,85 à 1,12 |
| `LANDCOVER_MULTIPLIERS.mineral` | 1 | facteur | choix : la rugosité compte déjà le caillou |
| `LANDCOVER_MULTIPLIERS.shrub` | 1 | facteur | mesuré, 0,64 à 1,05 |
| `LANDCOVER_MULTIPLIERS.open_forest` | 1 | facteur | choix, une seule trace |
| `LANDCOVER_MULTIPLIERS.forest` | 1 | facteur | choix, la mesure donne moins de 1 |
| `LANDCOVER_MULTIPLIERS.building` | 2 | facteur | choix |
| `GLACIER_AVOIDANCE` | 2 | facteur, sans effet du sol | choix |
| `STREAM_CROSSING_PENALTY` | 2 | facteur, ruisseau hors pont | choix |

En forêt, les traces hors sentier vont plus vite que dans l'herbe : elles suivent sans doute des sentiers absents d'OSM. Un sous-bois dense peut donc être plus lent que prévu.

Sur glacier, les traces avancent à l'allure normale du modèle. Le facteur 2 est une préférence de sécurité : un passage hors glacier est pris tant qu'il n'est pas deux fois plus long en temps.

## Sentiers OSM

Sur un sentier connu, seules comptent la pente et la classe : ni rugosité, ni sol, ni glacier. Le facteur est la préférence divisée par la vitesse de la classe, borné pour qu'un sentier garde toujours un avantage.

Sont écartées les voies interdites au piéton (`foot=no`, ou `access=private` et `no` sans autorisation à pied), les autoroutes et les via ferrata. Exception : une voie T5 ou T6 marquée `access=no` reste, l'étiquette y dit le plus souvent « pas un sentier » (choix d'auteur). Une échelle compte comme T4. Un tunnel de plus de 50 m reste dans la couche mais n'ouvre aucun passage en surface.

| paramètre | valeur | unité | origine |
|---|---|---|---|
| `TRAIL_PREFERENCE` | 0,85 | facteur | choix, vérifié au banc |
| `TRAIL_COST_RANGE` | 0,5 ; 0,95 | bornes du facteur | choix |
| `TRAIL_SPEED.trail_t1t2` | 1 | vitesse relative, référence | choix |
| `TRAIL_SPEED.trail_default` | 0,96 | sans cotation | mesuré, 0,92 à 0,99 |
| `TRAIL_SPEED.trail_t3` | 0,87 | vitesse relative | mesuré, 0,81 à 0,90 |
| `TRAIL_SPEED.trail_t4` | 0,75 | vitesse relative | mesuré, 0,61 à 0,82 |
| `TRAIL_SPEED.trail_t5` | 0,75 | vitesse relative | mesuré avec T4 |
| `TRAIL_SPEED.trail_t6` | 0,75 | vitesse relative | mesuré avec T4 |
| `TRAIL_BUFFER_M.trail` | 3 | m de part et d'autre, jusqu'à T3 | choix |
| `TRAIL_BUFFER_M.alpine` | 5 | m de part et d'autre, T4 à T6 | choix |

Les segments enregistrés suivent la même borne, mais l'évitement du glacier y reste appliqué.

## Pentes fermées par le profil

Hors sentier, une pente au-delà de la limite du profil est un mur. Un sentier connu reste ouvert, ainsi que les abords du départ et de l'arrivée.

| paramètre | valeur | unité | origine |
|---|---|---|---|
| `SLOPE_LIMIT_DEG.3` | 30 | degrés, randonnée T1 à T3 | choix |
| `SLOPE_LIMIT_DEG.4` | 40 | degrés, randonnée T4 | choix |
| `SLOPE_LIMIT_DEG.6` | 45 | degrés, randonnée T5 et T6 | choix |
| `STEEP_DEG` | 45 | degrés, passage signalé, et limite libre avec escalade | choix |
| `CLIMB_LIMIT_DEG` | 60 | degrés, ressauts en randonnée avec escalade | choix |
| `ALPINE_FREE_DEG` | 55 | degrés, libre en alpinisme | choix |
| `ALPINE_LIMIT_DEG` | 75 | degrés, ressauts en alpinisme | choix |
| `CLIMB_HEIGHT_M` | 60 | m, dénivelé maximal d'un ressaut | choix |
| `STEP_FACTOR` | 4 | facteur au-delà de 55°, hors sentier | choix |
| `ENDPOINT_CLEAR_M` | 30 | m ouverts autour du départ et de l'arrivée | choix |

La hauteur d'un ressaut se mesure dans la ligne de pente, donc de la même façon à 55 et à 75°. Une barre plus haute est fermée en entier, bords compris ; une vire de quelques mètres ne la coupe pas en deux. Un ressaut coûte plus cher à parcourir, pour que le tracé le franchisse au plus court au lieu de le longer. Chaque passage signalé est listé dans `steep_passages` (position, longueur, pente maximale, sur sentier ou non), avec la hauteur de chaque partie à plus de 55° dans `heights_m`.

Si rien ne passe dans le profil, la réponse a le statut `out_of_profile` : pas d'itinéraire principal, les tracés calculés avec les limites de l'alpinisme et glacier ouvert sont rendus en alternatives.

Source : `backend/alpineroute/cost/steep.py`

## Lacets et lissage

Sur la grille à 1 ou 2 m, le tracé est refait à 16 directions dans une bande autour de lui, et tourner coûte du temps. Au-delà de 23° de versant environ, des lacets montent plus vite que la ligne droite ; sans ce coût, ils se réduiraient à des dents de scie de 2 m. En pente trop raide, au-dessus d'une barre et sur un relief à 30 m, le demi-tour est assez cher pour que le tracé monte tout droit.

Le tracé rendu est ensuite lissé. Il ne quitte jamais les cellules ouvertes : là où il le ferait, le tracé de la grille reste. Distance, glacier, zones et passages raides sont relus sur le tracé lissé.

| paramètre | valeur | unité | origine |
|---|---|---|---|
| `HALF_TURN_S` | 10 | s par demi-tour, une part selon l'angle | choix, forme comparée aux traces |
| `TURN_LANE_M` | 40 | m de part et d'autre du tracé | choix |
| `TURN_STEEP_DEG` | 40 | degrés, versant où l'on monte tout droit | choix |
| `TURN_STEEP_FACTOR` | 30 | facteur du demi-tour sur ce terrain | choix |
| `TURN_DROP_M` | 50 | m dans la pente, distance à la barre du dessous | choix |
| `SMOOTH_M` | 9 | m, fenêtre du lissage | choix |

Source : `backend/alpineroute/routing/engine.py`, `backend/alpineroute/routing/pathfinding.py`

## Quand rien ne passe

Un passage étroit peut se fermer sur la grille à 5 m. Le calcul cherche alors où les murs sont les plus minces, et y refait un couloir large à maille fine, deux endroits au plus. S'il échoue, l'erreur `no_route` nomme le premier obstacle et son kilomètre.

| paramètre | valeur | unité | origine |
|---|---|---|---|
| `WIDE_WALL_M` | 150 | m de murs à traverser au plus pour essayer | choix |
| `WIDE_TRIES` | 2 | endroits essayés | choix |

## Relief à 30 m et espaces protégés

Hors sentier, ce terrain est fermé, puis rouvert avec un surcoût si rien d'autre ne passe.

| paramètre | valeur | unité | origine |
|---|---|---|---|
| `CLOSED_FACTOR` | 5 | facteur | choix |
| `OFFTRAIL_TOUCH_M` | 100 | m tolérés et signalés au total | choix |

## Barrières

Lues dans l'édition de données (OSM, et BD TOPO pour les lacs). Rivières, autoroutes, falaises et lacs sont infranchissables, sauf là où passe un sentier connu ou un pont.

| paramètre | valeur | unité | origine |
|---|---|---|---|
| `RIVER_BUFFER_M` | 5 | m de part et d'autre | choix |
| `STREAM_BUFFER_M` | 2 | m de part et d'autre | choix |
| `CLIFF_BUFFER_M` | 2 | m de part et d'autre | choix |
| `MOTORWAY_BUFFER_M` | 5 | m de part et d'autre | choix |

## Ce qui est affiché sans entrer dans le coût

### Dénivelé

Le D+ se lit sur le MNT Lidar le long du tracé, avec un seuil : une variation plus petite est du bruit de relief, qui gonflerait la somme de moitié.

### Durée

La durée de marche reprend les vitesses ci-dessus, sans aucune préférence (ni `TRAIL_PREFERENCE`, ni `GLACIER_AVOIDANCE`), par tronçons de 50 m. La durée affichée est la durée écoulée, pauses comprises : la durée de marche multipliée par ce que montrent les traces horodatées, selon l'activité.

| paramètre | valeur | unité | origine |
|---|---|---|---|
| `DPLUS_THRESHOLD_M` | 5 | m, seuil du dénivelé | mesuré |
| `DURATION_FACTORS.hiking` | 1,05 ; 1,2 ; 1,6 ; 2,2 | P25, médiane, P75, P90 | mesuré |
| `DURATION_FACTORS.alpinism` | 1,45 ; 1,8 ; 2,2 ; 3,85 | P25, médiane, P75, P90 | mesuré |
| `HYPOXIA_PER_KM` | 0,063 | par 1 000 m, sans acclimatation | publié pour l'effort maximal, choix pour la durée |
| `HYPOXIA_ABOVE_M` | 2500 | m, altitude de départ | choix |

La fourchette va de P25 à P75. P90 donne la durée prudente et l'heure limite de départ (coucher du soleil moins P90) ; il est arrondi au-dessus, puis augmenté de 10 %. En randonnée, il reste ainsi au-dessus des repères de la norme allemande DIN 33466 (4 km/h, 300 m/h en montée, 500 m/h en descente, la plus petite des deux durées comptée pour moitié, sans pause) sur les 27 randonnées horodatées du jeu.

Sur les 26 couples horodatés du jeu de référence, 50 % des durées réelles tombent dans la fourchette et 92 % sous P90. Pour une trace laissée hors du calage : 46 % et 88 %.

### Ensoleillement

Pour chaque tronçon de 100 m, l'heure de passage (médiane) et la part du rayonnement direct reçue par le versant le 15 du mois choisi, ombre du relief comprise. L'horizon est préparé dans l'édition de données, dans 36 directions et jusqu'à 20 km.

Le rayonnement diffus et le rayonnement réfléchi sont écartés : ils dépendent des nuages et de la neige du jour. Une zone « à l'ombre » n'est donc pas noire en réalité.

Source : `backend/alpineroute/routing/summary.py`, `backend/alpineroute/cost/radiation.py`

## Limites

- **Pas de détection de crevasses** : le masque donne les contours glaciaires mais pas la structure interne.
- **Calage** : 26 traces, 22 avec du hors sentier, aucune sur névé. Il en faudrait 25 à 48 par type de terrain pour un réglage à 10 % près.
- **Marcheurs** : les traces viennent de gens qui publient leurs sorties, sans doute plus rapides que la moyenne.
- **Alpinisme** : le tracé calculé passe moins souvent hors sentier que les vraies courses.

## Références

- Wood A., Mackaness W., Simpson T.I., Armstrong J.D. (2023), Improved prediction of hiking speeds using a data driven approach, PLOS ONE 18(12):e0295848, [doi:10.1371/journal.pone.0295848](https://doi.org/10.1371/journal.pone.0295848)
- Campbell M.J., Cutler S.L., Dennison P.E. (2024), A singular, broadly-applicable model for estimating on- and off-path walking travel rates using airborne lidar data, Scientific Reports 14:21393, [doi:10.1038/s41598-024-71359-6](https://doi.org/10.1038/s41598-024-71359-6)
- Wehrlin J.P., Hallén J. (2006), Linear decrease in VO2max and performance with increasing altitude in endurance athletes, European Journal of Applied Physiology 96:404-412, [doi:10.1007/s00421-005-0081-9](https://doi.org/10.1007/s00421-005-0081-9)
- Tobler W. (1993), Three presentations on geographical analysis and modeling, NCGIA Technical Report 93-1
