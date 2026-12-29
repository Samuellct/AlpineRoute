# Termes affichés

Chaque texte visible du frontend a une ligne ici, avec d'où vient le terme. `npm run check:terms` (job frontend de la CI) relève les chaînes de `frontend/src` et échoue sur toute chaîne absente du registre, sauf si elle n'est faite que de nombres, d'unités et de noms propres listés plus bas. `node scripts/check-ui-terms.mjs --list` donne le relevé complet avec fichier et ligne.

Un nouveau texte d'interface entre au registre avec son assise avant d'être affiché. Un terme sans assise réelle (jargon du moteur, anglicisme) porte la mention « à revoir ».

La colonne « relu » indique que le libellé et son assise ont été relus.

## Noms propres

- AlpineRoute
- IGN
- OSM
- MapTiler
- Valhalla
- Tobler
- GPX
- GeoJSON
- Lidar
- HD
- Dijkstra

## Unités

- m
- km
- h
- min
- s
- %
- °

## Registre

| terme affiché | assise | relu |
|---|---|---|
| Départ | itinéraire, point de départ | oui |
| Arrivée | itinéraire, point d'arrivée | oui |
| Rechercher un lieu | interface courante | oui |
| Recherche | interface courante (recherche en cours) | oui |
| Calcul | onglet et ligne de résultat : le calcul d'itinéraire | oui |
| Calculer | interface courante | oui |
| Calcul en cours | interface courante | oui |
| Historique | interface courante (calculs sauvegardés) | oui |
| Chargement | interface courante | oui |
| Aucune | interface courante (aucune variante) | oui |
| Aucune route sauvegardée | interface courante | oui |
| Aucune zone | interface courante | oui |
| Annuler | interface courante | oui |
| Valider | interface courante | oui |
| Sauvegarder | interface courante | oui |
| Sauvegarde | interface courante (sauvegarde en cours) | oui |
| Erreur | interface courante, préfixe des erreurs HTTP | oui |
| Nom | interface courante (nom d'une zone) | oui |
| Type | interface courante (type de zone ou de segment) | oui |
| Nouvelle zone | interface courante | oui |
| suppr | abréviation de « supprimer », bouton de l'historique | oui |
| Reset | anglicisme pour « réinitialiser », à revoir | oui |
| Résultats | interface courante | oui |
| Route | itinéraire calculé, numéroté (« Route 1/3 ») | oui |
| (optimale) | variante de coût minimal parmi les itinéraires calculés | oui |
| Routes alternatives | variantes du calcul, nombre demandé | oui |
| Afficher le profil | profil altimétrique, vocabulaire cartographique | oui |
| Masquer le profil | profil altimétrique, vocabulaire cartographique | oui |
| Profil | profil du marcheur : cotation, glacier, escalade (même mot que le profil altimétrique, à revoir) | oui |
| Distance | grandeur de l'itinéraire | oui |
| Dist | abréviation de « distance », popups des traces | oui |
| D+ | dénivelé positif, usage montagne courant | oui |
| D- | dénivelé négatif, usage montagne courant | oui |
| Altitude | grandeur géographique, calque et infobulle du profil | oui |
| Durée | durée écoulée, pauses comprises : la moitié des sorties tombe dans la fourchette | oui |
| à | borne haute d'une fourchette | oui |
| Durée prudente | durée que neuf sorties sur dix ne dépassent pas | oui |
| Départ au plus tard | heure de départ pour arriver avant le coucher du soleil avec la durée prudente | oui |
| plus d'un jour | la durée prudente dépasse la journée | oui |
| Glacier | surface glaciaire, ligne de résultat et option du profil | oui |
| Glaciers | calque et légende des contours glaciaires (BD TOPO, RGI 7.0) | oui |
| Glacier autorisé | option du profil : itinéraire sur glacier admis | oui |
| Glacier exclu | option du profil : glacier hors de l'itinéraire principal | oui |
| Escalade et via ferrata | option du profil, ways OSM `via_ferrata` et passages d'escalade | oui |
| Escalade et via ferrata autorisées | état de l'option du profil | oui |
| Escalade et via ferrata exclues | état de l'option du profil | oui |
| Cotation | cotation d'une course, vocabulaire montagne | oui |
| Profil de randonnée | titre de la fenêtre du profil, activité randonnée | oui |
| Profil d'alpinisme | titre de la fenêtre du profil, activité alpinisme | oui |
| Oui | réponse à une option du profil | oui |
| Non | réponse à une option du profil | oui |
| Chemin bien tracé | T1, résumé de l'échelle de randonnée du Club alpin suisse (2023) | oui |
| Sentier continu, parfois raide | T2, même source | oui |
| Passages exposés, mains parfois utiles | T3, même source | oui |
| Souvent sans sentier, escalade facile (I) | T4, même source | oui |
| Terrain exposé, escalade facile (I-II) | T5, même source | oui |
| Très exposé, escalade plus longue (II) | T6, même source | oui |
| cotation au-dessus du profil | motif hors profil, écrit dans le GPX | oui |
| via ferrata | motif hors profil, écrit dans le GPX | oui |
| glacier | motif hors profil, écrit dans le GPX | oui |
| pente trop raide | motif hors profil, écrit dans le GPX | oui |
| zone interdite | motif hors profil, écrit dans le GPX | oui |
| Cotation maximale | plafond de l'échelle SAC choisi dans le profil | oui |
| T | préfixe de l'échelle de randonnée SAC (T1 à T6, `sac_scale` OSM) | oui |
| F | cotation alpine française, facile | oui |
| PD | cotation alpine française, peu difficile | oui |
| AD | cotation alpine française, assez difficile | oui |
| D | cotation alpine française, difficile | oui |
| TD | cotation alpine française, très difficile | oui |
| ED | cotation alpine française, extrêmement difficile | oui |
| Acclimatation altitude | acclimatation à l'altitude ; sans elle, les durées hautes s'allongent au-dessus de 2 500 m | oui |
| Mois prévu pour la course | course : sortie d'alpinisme, vocabulaire montagne | oui |
| Heure de départ | heure du départ, pour les heures de passage | oui |
| Ensoleillement | soleil direct reçu par le versant à l'heure de passage, texte d'accessibilité de la bande | oui |
| Janvier | calendrier | oui |
| Février | calendrier | oui |
| Mars | calendrier | oui |
| Avril | calendrier | oui |
| Mai | calendrier | oui |
| Juin | calendrier | oui |
| Juillet | calendrier | oui |
| Août | calendrier | oui |
| Septembre | calendrier | oui |
| Octobre | calendrier | oui |
| Novembre | calendrier | oui |
| Décembre | calendrier | oui |
| Résolution | taille du pixel du MNT, vocabulaire SIG | oui |
| Altitude MNT | calque du MNT IGN en couleurs | oui |
| Relief 3D | relief de la carte en trois dimensions, cartographie | oui |
| Calques | couches superposées à la carte, cartographie web | oui |
| Fond | fond de carte, cartographie | oui |
| Plan IGN | produit IGN Plan IGN v2 | oui |
| Satellite IGN | orthophotographies IGN (photos aériennes, pas satellite), à revoir | oui |
| Topo | fond topographique MapTiler | oui |
| Satellite | imagerie satellite MapTiler | oui |
| Pentes | carte des pentes IGN (couche `SLOPES.MOUNTAIN`) | oui |
| Coût | calque de la surface de coût du calcul, jargon du moteur | oui |
| Surface de coût | grille de coût de traversée, vocabulaire SIG ; aussi étape du calcul | oui |
| Traces | calque des traces GPX d'alpinisme | oui |
| Traces alpines | traces GPX d'alpinisme, légende | oui |
| Segments | calque des tronçons de terrain tirés des GPX | oui |
| Segments terrain | tronçons de terrain tirés des GPX, légende | oui |
| Segment | tronçon de terrain, légende | oui |
| Passages raides | parties de la trace à plus de 45°, légende | oui |
| 45 à 55° | pente du terrain, légende des passages raides | oui |
| Plus de 55° | pente du terrain, légende des passages raides | oui |
| Activité | randonnée ou alpinisme, texte d'accessibilité | oui |
| Randonnée | marche en montagne, activité du calcul | oui |
| Alpinisme | course avec crampons, piolets, corde ; activité du calcul | oui |
| Raster | mode de calcul hors sentier sur la grille du MNT, jargon du moteur, à revoir | oui |
| Réseau OSM | mode de calcul sur les sentiers OpenStreetMap | oui |
| Hybride | mode de calcul raster plus réseau, jargon du moteur, à revoir | oui |
| Pont raster | tronçon hors sentier entre deux morceaux de réseau, jargon du moteur, à revoir | oui |
| Valhalla indisponible | moteur de routage Valhalla absent, repli raster | oui |
| Export GPX | export au format GPX | oui |
| Export Geojson | export au format GeoJSON (casse à corriger) | oui |
| Export résultats | étape du calcul : écriture des résultats | oui |
| Zones de danger | zones tracées par l'utilisateur, pénalisées dans le calcul | oui |
| Dessiner zone | outil de dessin d'une zone | oui |
| Annuler dessin | outil de dessin d'une zone | oui |
| Cliquer pour placer les sommets, double-clic pour terminer | consigne de l'outil de dessin, texte d'aide à revoir | oui |
| Crevasse | danger glaciaire, vocabulaire montagne | oui |
| Serac | sérac, danger glaciaire (accent manquant à corriger) | oui |
| Corniche | corniche de neige, vocabulaire montagne | oui |
| Chute de pierres | danger objectif, vocabulaire montagne | oui |
| Interdit | zone exclue du calcul | oui |
| Personnalise | zone de type libre (accent manquant à corriger) | oui |
| Multiplicateur cout | facteur appliqué au coût de la zone, jargon du moteur (accent manquant), à revoir | oui |
| ex: Crevasses Geant | exemple de nom de zone (Géant sans accent) | oui |
| Initialisation | étape du calcul | oui |
| Vérification cache | étape du calcul : cache de la surface de coût | oui |
| Calcul emprise | étape du calcul : emprise, zone géographique du calcul (SIG) | oui |
| Téléchargement MNT | étape du calcul : dalles Lidar HD IGN | oui |
| Analyse terrain | étape du calcul : pente, rugosité | oui |
| Occupation du sol | étape du calcul : BD TOPO, ESA WorldCover | oui |
| Détection glaciers | étape du calcul : BD TOPO, RGI 7.0 | oui |
| Sentiers OSM | étape du calcul : sentiers OpenStreetMap | oui |
| Traces GPX | étape du calcul : traces GPX indexées | oui |
| Zones utilisateur | étape du calcul : zones de danger tracées | oui |
| Recherche de chemin | étape du calcul : plus court chemin sur la grille | oui |
| Réseau routier | étape du calcul : routage Valhalla | oui |
| Terminé | étape du calcul | oui |
| Taille du pixel MNT en metres. Plus petit = plus precis mais plus lent | infobulle d'aide, retrait prévu en V4 | oui |
| Nombre de variantes calculees par penalisation du chemin optimal | infobulle d'aide, retrait prévu en V4 | oui |
| Prend en compte la direction de marche (montee/descente). Plus lent mais plus realiste | infobulle d'aide, retrait prévu en V4 | oui |
