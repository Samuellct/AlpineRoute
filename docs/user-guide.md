# Guide utilisateur

Guide pour utiliser AlpineRoute.

## Calcul d'un itinéraire

1. Ouvrir l'application dans le navigateur (`http://localhost:5173` en dev local, ou `http://localhost:3000` via Docker).
2. Placer le départ et l'arrivée : cliquer sur la carte (marqueur vert = départ, rouge = arrivée, ou taper un nom de lieu dans les champs texte puis Entrée, et choisir dans la liste).
3. Dans le panneau latéral (onglet "Calcul"), ajuster les paramètres si besoin (voir section *Paramètres*).
4. Cliquer sur **Calculer**. Une barre de progression affiche l'avancement du pipeline (Téléchargement Lidar, analyse terrain, calcul de coût, pathfinding...).
5. Le calcul prend en moyenne entre 10s et 3min selon la taille de la zone et la résolution choisie. Le premier calcul sur une zone est plus lent car il faut télécharger les dalles lidar depuis l'API IGN.

## Résultats

Une fois le calcul terminé :

- La route optimale s'affiche sur la carte.
- Si des routes alternatives ont été demandées, elles s'affichent en gris. Cliquer sur une route alternative pour la sélectionner.
- Un **badge stratégie** indique le mode de routage utilisé : Réseau (vert, tout Valhalla), Hybride (bleu, Valhalla + raster), Raster (orange, pathfinding complet sur grille lidar).
- Le panneau latéral affiche les **stats** : distance, dénivelé positif/négatif, temps estimé, pourcentage de glacier, coût total, temps de calcul.
- Le **profil altimétrique** apparaît en bas de la carte. Survoler le profil pour voir la position correspondante sur la carte.

## Export

Deux boutons d'export sont disponibles sous les stats :

- **GeoJSON** : télécharge le trace au format GeoJSON (pratique pour le debug).
- **GPX** : télécharge le trace au format GPX, compatible avec les montres GPS notamment.

## Fonds de carte

Le selecteur en bas a droite de la carte permet de choisir entre 4 fonds :

- **Plan IGN** : carte topographique IGN (sentiers, courbes de niveau).
- **Satellite IGN** : imagerie aérienne IGN.
- **Topo**, **Satellite** : fonds de carte MapTiler utilisée pour l'étranger.

## Zones de danger

Les zones de danger permettent de définir des polygones où le cout de passage est augmenté, ce qui force le pathfinding à les éviter.

1. Dans le panneau lateral, section "Zones de danger", cliquer sur **Ajouter une zone**.
2. Dessiner un polygone sur la carte et double-cliquer pour fermer le polygone.
3. Renseigner le nom, le type (crevasse, serac, corniche, chute de pierres, interdit, custom) et le multiplicateur de cout.
4. Le multiplicateur renchérit le passage hors sentier : à 100, le calcul contourne la zone dès qu'il le peut.
5. Une zone « Interdit » est fermée, sur sentier comme hors sentier. S'il n'y a pas d'autre passage, le tracé qui la traverse est montré en alternative hors profil, avec le motif « zone interdite ».
6. Une zone d'un autre type ne ferme rien. Le hors-sentier l'évite selon son multiplicateur, un sentier ou une trace GPX peut la traverser, et un avertissement donne alors son nom et la longueur parcourue.

Tags de zone :
- `crevasse`
- `serac`
- `cornice`
- `rockfall`
- `Interdit` : zone fermée, le multiplicateur n'y change rien
- `custom` : autre danger defini par l'utilisateur

## Historique

L'onglet "Historique" dans le panneau lateral liste les routes calculées précédemment (stockées en SQLite locale).

- Cliquer sur une route pour la recharger et l'afficher sur la carte.
- Le bouton de suppression efface définitivement une route de l'historique.
- Les routes sont triées par date (plus récentes en premier).

## Paramètres et leur effet

| Paramètre | Valeurs | Effet |
|-----------|---------|-------|
| Randonnée / Alpinisme | Randonnée, T2 | Le premier passage en alpinisme demande la cotation, le glacier et l'escalade. Fixe les pentes acceptées hors sentier et garde un profil par activité. En alpinisme, le calcul passe jusqu'à 55°, et par des passages courts jusqu'à 75°. |
| Mois | Janvier - Décembre | Fixe la course du soleil : ensoleillement et heure limite de départ. Sans effet sur le tracé. |
| Heure de départ | 8 h en randonnée, 5 h en alpinisme par défaut | Décale les heures de passage et l'ensoleillement, sans relancer le calcul. |
| Routes alternatives | 0-5 (2 par défaut) | Nombre de traces supplémentaires calculées via la méthode de pénalité. |
| Acclimatation altitude | oui/non | Sans acclimatation, les durées hautes s'allongent au-dessus de 2 500 m. Sans effet sur le tracé. |
| Terrain 3D | on/off | Active la vue en relief sur la carte. |

## Calques

Les calques sont accessibles depuis le sélecteur en bas à droite de la carte :

- **Pentes** : couche de pentes coloree.
- **Glaciers** : contours glaciaires en bleu semi-transparent. Se rafraîchit au déplacement de la carte.
- **Cout** : heatmap de la surface de cout du chemin (vert = facile, rouge = difficile). Disponible uniquement après un calcul de trace.
- **Traces alpinisme** : courses indexées depuis les fichiers GPX, colorées par cotation. Tooltip au survol.
- **Segments terrain** : connexions locales (échelles, passages glaciers, etc.) en pointillé jaune.

## Durée et ensoleillement

La durée compte les pauses. C'est une fourchette : la moitié des sorties réelles tombe dedans. La durée prudente est celle que neuf sorties sur dix ne dépassent pas ; elle sert à calculer l'heure de départ au plus tard, pour arriver avant le coucher du soleil. Cette heure passe en orange quand le départ choisi est plus tardif. Les bornes viennent de 26 traces du massif du Mont-Blanc, avec leurs habitudes.

Sous le profil altimétrique, une bande montre le soleil direct à l'heure de passage : jaune vif de face, sourd en lumière rasante, gris à l'ombre du relief, presque noir la nuit. Elle n'existe que dans le Mont-Blanc français.

## Passages raides

Les parties de la trace à plus de 45° sont surlignées : orange de 45 à 55°, rouge au-delà. Leur longueur est indiquée sous les résultats. Un itinéraire calculé seulement sur des sentiers OSM par Valhalla n'est pas concerné.

Pour écarter un passage, dessiner dessus une zone « Interdit » puis recalculer.

## Limites connues

- **Dépendance Valhalla** : le routage réseau et hybride nécessite Valhalla (lancé par Docker). Sans Valhalla, le pipeline bascule automatiquement en raster pur.
- **Zone de calcul** : La zone s'étend à 4km autour des points de départ et d'arrivée.
- **Bbox max 30km** : La zone de calcul est limitée à 30x30 km. Pour des traversées plus longues, découper en étapes.
- **Premier calcul lent** : Hors du Mont-Blanc français, le téléchargement des dalles Lidar peut prendre 1-5 min au premier usage sur une zone. Les dalles sont ensuite en cache local.
- **Occupation du sol** : BD TOPO dans le Mont-Blanc français ; ailleurs WorldCover à 10 m, souvent faux en altitude.
- **Précision glaciers** : les contours glaciaires viennent de la BD TOPO en France (2020 à 2026 selon le glacier) et du RGI 7.0 ailleurs (2003 pour la plupart). Les glaciers reculent vite, un contour peut être en retard de quelques années.
