# Guide utilisateur

Guide pour utiliser Izardo.

## Calcul d'un itinéraire

1. Ouvrir l'application dans le navigateur (`http://localhost:5173` en dev local, ou `http://localhost:3000` via Docker).
2. Placer le départ (rond vert) et l'arrivée (carré rouge) : cliquer sur la carte, ou taper un nom de lieu puis Entrée et choisir dans la liste. « Choisir sur la carte », au bas de la liste, replace un point déjà posé. Les deux marqueurs se déplacent aussi à la souris ou au doigt.
3. Choisir randonnée ou alpinisme, le mois et l'heure de départ. « Neige sur place » reste sur « Je ne sais pas » tant qu'on n'a pas d'information récente.
4. Cliquer sur **Calculer**. La première fois, une fenêtre demande le niveau. L'étape en cours s'affiche à la place des boutons, avec « Annuler ».

Le calcul prend de quelques secondes à deux minutes environ, plus sur une zone jamais calculée hors du Mont-Blanc français, le temps de télécharger le relief.

Une coupure du réseau pendant un calcul ne le perd pas : le suivi reprend dès que le serveur répond. Ouvrir un itinéraire de l'historique abandonne le calcul en cours, comme « Annuler ».

Sur téléphone, tout se fait de la même façon : la saisie est en haut de l'écran, la fiche arrive par le bas. La poignée de la fiche se tire ou se touche pour changer sa hauteur.

## La fiche

De haut en bas :

- le trajet, avec le crayon pour le modifier et la roue pour les réglages ;
- la durée, la distance et le dénivelé positif ;
- le passage clé, c'est-à-dire l'endroit le plus difficile, avec son kilomètre et l'origine du tracé ;
- ce qui demande de la vigilance, en gras : autres passages raides, glacier, hors sentier calculé, heure limite de départ. Une flèche à droite : la ligne s'ouvre pour donner le détail ;
- la neige vue par satellite, si un jour est donné et qu'il y en a ;
- la neige probable, avec le lien vers le bulletin d'avalanche de novembre à mai ;
- « Bon à savoir », replié : image de neige, espace protégé ou inconnu, trace dessinée, sentiers sans cotation, données anciennes ;
- le parcours, en quelques étapes : les sentiers de difficulté voisine vont ensemble, avec la longueur et l'heure. Ouvrir une étape montre ses tronçons, puis la pente, le kilomètre, l'origine du tracé et sa date. Le tronçon choisi ressort sur la carte et sur le profil. Toucher le tracé sur la carte fait pareil ;
- les autres itinéraires, avec l'écart de durée ; un clic les affiche ;
- la date des sentiers, un lien vers les conditions du massif et le 112 ;
- les détails du calcul, repliés.

Loin du Mont-Blanc, la fiche dit ce qui manque : « Relief incomplet » quand l'IGN n'a pas encore tout le relief Lidar de la zone, « Espaces protégés inconnus », et plus rarement « Sentiers inconnus ici ».

« Dangers non évalués » reste toujours affiché : l'application ne connaît ni les crevasses, ni les chutes de pierres, ni la météo.

Un réglage, un point ou une zone modifié après le calcul marque la fiche comme périmée et propose de recalculer. L'heure de départ ne compte pas : elle décale seulement les heures de passage.

Le bouton « Profil » montre ou cache le profil d'altitude. La barre du haut donne le terrain, les bandes de couleur les passages raides, la barre du bas le soleil. Survoler le profil montre le point sur la carte.

## Éviter un passage

Ouvrir le passage, cliquer sur « Éviter ce passage », puis sur « Recalculer ». Le passage devient une petite zone interdite, rangée dans les zones à éviter. Elle compte aussi pour les calculs suivants, jusqu'à sa suppression.

S'il n'y a pas d'autre chemin, l'itinéraire qui la traverse est montré quand même, avec le motif « zone interdite ».

## Export

« Exporter » donne un fichier GPX pour une montre ou une autre application. Il est coupé en tronçons, chacun avec sa source et sa difficulté, et sa description reprend le niveau, les avertissements et les dates des données. L'export GeoJSON n'apparaît qu'en mode développeur (`ALPINEROUTE_DEV_LAYERS=1`), dans les détails du calcul.

## Réglages

| Réglage | Effet |
|---|---|
| Difficulté maximale, T1 à T6 | Plafond des sentiers, et pente acceptée hors sentier. T2 d'office en randonnée, rien d'office en alpinisme. |
| Glacier, escalade et via ferrata | Exclus, ils n'apparaissent que dans un itinéraire signalé hors du niveau. |
| Pente maximale hors sentier | De 20 à 45° en randonnée, de 30 à 60° en alpinisme. Sans choix, elle suit la difficulté maximale. |
| Hauteur des ressauts | Passages plus raides que cette pente, de 0 à 60 m de haut. En alpinisme, ou avec l'escalade. |
| Rester sur les sentiers | Un chemin connu passe toujours devant le hors sentier, même beaucoup plus long. |
| Éviter le glacier | En alpinisme, glacier accepté. Actif d'office : un passage hors glacier est pris s'il n'est pas deux fois plus long. |
| Allure | Lente, normale ou rapide. Change les durées ; rapide ne change pas l'heure limite de départ. |
| Acclimaté à l'altitude | Sinon, les durées s'allongent au-dessus de 2 500 m. Sans effet sur le tracé. |
| Autres itinéraires | De 0 à 5, 2 d'office. |
| Zones à éviter | Liste, suppression et dessin. |

Chaque activité garde son niveau et ses réglages. En alpinisme, la fenêtre du niveau propose 45° et des ressauts de 30 m, à changer selon son habitude ; un ressaut ne dépasse jamais 75°. S'il existe un chemin ou une course connus, même deux fois plus longs, ils restent devant une face raide calculée sur le relief ; elle est proposée ensuite, sous le nom « Hors sentier raide ». Le mois fixe la course du soleil et la neige probable, sans effet sur le tracé.

## Neige

Le calcul suppose un terrain sec. La neige ne change pas l'itinéraire, elle est signalée. Cotations et durée restent celles de l'été, et le risque d'avalanche n'est pas évalué : le bulletin de Météo-France est en lien. En hiver l'alerte se déclenche bas, à partir de 600 m en janvier, parfois sur un sol sans neige.

- **Sans rien préciser**, une règle par mois et par altitude dit où elle est probable.
- **Névés** : la neige est signalée plus bas, comme au mois voisin le plus enneigé.
- **Terrain sec** : plus d'alerte hors des glaciers, sauf là où une image montre de la neige.
- **Jour (facultatif)** : ce champ n'apparaît que si le mois choisi touche les 15 prochains jours. Izardo regarde alors la dernière image satellite du massif. La fiche donne la date de l'image, et dit si elle montre de la neige ou non. Une image sans neige n'efface pas l'alerte du mois.

Une image vaut quelques jours. Elle ne voit rien sous les nuages, à l'ombre ou en forêt : là, seule la règle par mois reste. Elle ne dit ni l'épaisseur, ni la dureté, ni le risque d'avalanche, et sur un glacier la neige cache les crevasses.

## Zones à éviter

1. Dans les réglages, cliquer sur **Dessiner une zone**.
2. Poser les coins sur la carte ; toucher deux fois pour finir. « Annuler » ou Échap abandonne le dessin.
3. Donner un nom et un type.

Une zone « Interdit » est fermée, sur sentier comme hors sentier. Les autres types (crevasse, sérac, corniche, chute de pierres, autre) ne ferment rien : le hors-sentier les contourne selon la force choisie, de 1 à 10 000, un sentier peut les traverser, et une alerte donne alors leur nom et la longueur parcourue.

Une suppression se rattrape pendant 8 secondes avec « Rétablir ».

## Historique

La ligne « Historique », sous la saisie, se déplie sur les itinéraires enregistrés, du plus récent au plus ancien. Un clic en rouvre un. Il porte le nom des deux lieux quand ils viennent de la recherche.

## Calques et fonds de carte

Le premier bouton en haut à droite de la carte ouvre les calques et la légende de ce qui est affiché. Les crédits, en bas, suivent le fond, et « Sources » liste les données et leurs licences.

- **OSM**, le fond par défaut : fabriqué avec les données du calcul. Un itinéraire sur sentier suit donc le sentier dessiné. Il montre la cotation des sentiers, les glaciers, les refuges, les sommets et, sur le Mont-Blanc, les courbes de niveau du Lidar. Il couvre les Alpes françaises et leur bordure ; au-delà, le plan IGN prend le relais et la carte le dit.
- **IGN** : carte topographique. Ses sentiers viennent d'un autre relevé : compter quelques mètres d'écart, et des sentiers absents en haute montagne.
- **Photos** : photos aériennes de l'IGN.

| Calque | Contenu |
|---|---|
| Difficulté des sentiers | couleur des sentiers du fond OSM selon leur cotation |
| Pentes | carte de l'IGN : 30 à 35°, 35 à 40°, 40 à 45°, plus de 45°. Rien n'est coloré sous 30° |
| Glaciers | contours des glaciers |
| Traces de courses | courses et liaisons de la bibliothèque GPX, en vert d'eau avec leur nom : trait plein si la trace a été relevée sur le terrain, tirets si elle a été dessinée. Un clic ouvre la fiche : cotation, longueur, source, date |
| Coût du passage, Altitude | mode développeur seulement |

Aucune trace GPX n'est mêlée au fond de carte : ses sentiers viennent tous d'OpenStreetMap. Le calcul se sert des deux.

Le bouton **3D** incline la carte sur le relief du calcul, à sa vraie hauteur : Lidar sur le Mont-Blanc, 30 m ailleurs. Si l'itinéraire est entièrement à l'écran, la vue se tourne vers l'amont.

## Durée et ensoleillement

La durée compte les pauses. C'est une fourchette : la moitié des sorties réelles tombe dedans. La durée prudente, dans les détails du calcul, est celle que neuf sorties sur dix ne dépassent pas ; l'alerte « Partir avant » en tire l'heure de départ qui fait arriver avant le coucher du soleil. Elle ne tient compte que de la lumière : sur neige ou glacier, le regel impose souvent de partir bien plus tôt. Les bornes viennent de 26 traces du massif du Mont-Blanc, avec leurs habitudes.

Sous le profil altimétrique, une bande montre le soleil direct à l'heure de passage : jaune vif de face, sourd en lumière rasante, gris à l'ombre du relief, presque noir la nuit. Elle n'existe que dans le Mont-Blanc français.

## Passages raides

Les parties de la trace à plus de 45° sont en brun-orange jusqu'à 55°, en bordeaux au-delà. La fiche regroupe ceux qui se suivent à moins de 150 m, et ne liste pas ceux de moins de 15 m s'ils restent sous 55°. Un itinéraire calculé seulement sur des sentiers OSM par Valhalla n'est pas concerné.

## Limites connues

- **Dépendance Valhalla** : le routage réseau et hybride nécessite Valhalla (lancé par Docker). Sans Valhalla, le pipeline bascule automatiquement en raster pur.
- **Zone de calcul** : La zone s'étend à 4km autour des points de départ et d'arrivée.
- **Bbox max 30km** : La zone de calcul est limitée à 30x30 km. Pour des traversées plus longues, découper en étapes.
- **Premier calcul lent** : Hors du Mont-Blanc français, le téléchargement des dalles Lidar peut prendre 1-5 min au premier usage sur une zone. Les dalles sont ensuite en cache local.
- **Occupation du sol** : BD TOPO dans le Mont-Blanc français ; ailleurs WorldCover à 10 m, souvent faux en altitude.
- **Précision glaciers** : les contours glaciaires viennent de la BD TOPO en France (2020 à 2026 selon le glacier) et du RGI 7.0 ailleurs (2003 pour la plupart). Les glaciers reculent vite, un contour peut être en retard de quelques années.
