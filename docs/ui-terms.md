# Termes affichés

Les textes affichés vivent dans `frontend/src/locales/fr.json` et chacun a une ligne ici, avec d'où vient le terme. `{}` tient la place d'une valeur. `npm run check:terms` (job frontend de la CI) échoue sur un texte sans ligne, sur une chaîne écrite en dur dans le code et sur une clé que rien n'affiche. Nombres, unités et noms propres listés plus bas sont admis. `node scripts/check-ui-terms.mjs --list` donne le relevé complet.

Chaque code que le serveur envoie seul (erreur, étape, couche, motif) a sa phrase dans `fr.json`, sinon le contrôle échoue aussi.

Un nouveau texte d'interface entre au registre avec son assise avant d'être affiché. Une entrée marquée « à corriger » ou « à revoir » fait échouer le contrôle, comme les mots « sûr », « optimal » et « vérifié » (« non vérifié » est permis).

La colonne « relu » indique que le libellé et son assise ont été relus.

## Noms propres

Izardo est le nom affiché de l'app. Identifiant Android prévu : `io.github.samuellct.izardo`.

- Izardo
- IGN
- OSM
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
| Route #{} | itinéraire enregistré sans nom, avec son numéro | oui |
| Aucune zone | interface courante | oui |
| Annuler | interface courante | oui |
| Valider | interface courante | oui |
| Sauvegarder | interface courante | oui |
| Sauvegarde | interface courante (sauvegarde en cours) | oui |
| Nom | interface courante (nom d'une zone) | oui |
| Type | interface courante (type de zone) | oui |
| Type: {} | type de segment, popup | oui |
| Nouvelle zone | interface courante | oui |
| suppr | abréviation de « supprimer », bouton de l'historique | oui |
| Résultats | interface courante | oui |
| Itinéraire {} | itinéraire calculé, numéroté dans la liste (« Itinéraire 2 ») ; une course connue y porte son nom | oui |
| Routes alternatives | variantes du calcul, nombre demandé | oui |
| Distance | grandeur de l'itinéraire | oui |
| Dist: {}km | abréviation de « distance », popups des traces | oui |
| D+ | dénivelé positif, usage montagne courant | oui |
| D+: {}m | dénivelé positif, popups et historique | oui |
| D- | dénivelé négatif, usage montagne courant | oui |
| Altitude | grandeur géographique, calque et infobulle du profil | oui |
| Durée | durée écoulée, pauses comprises : la moitié des sorties tombe dans la fourchette | oui |
| {} à {} | fourchette, bornes comprises | oui |
| Durée prudente | durée que neuf sorties sur dix ne dépassent pas | oui |
| plus d'un jour | la durée prudente dépasse la journée | oui |
| Glacier | surface glaciaire, ligne de résultat et option du profil | oui |
| Glaciers | calque et légende des contours glaciaires (BD TOPO, RGI 7.0) | oui |
| Glacier autorisé | option du profil : itinéraire sur glacier admis | oui |
| Glacier exclu | option du profil : glacier hors de l'itinéraire principal | oui |
| Escalade et via ferrata | option du profil, ways OSM `via_ferrata` et passages d'escalade | oui |
| Escalade et via ferrata autorisées | état de l'option du profil | oui |
| Escalade et via ferrata exclues | état de l'option du profil | oui |
| Cotation: {} | cotation d'une course, vocabulaire montagne | oui |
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
| pente non vérifiée | motif hors profil, écrit dans le GPX : hors sentier sur relief à 30 m | oui |
| hors sentier interdit | motif hors profil, écrit dans le GPX : espace protégé | oui |
| trace dessinée sur glacier | motif hors profil, écrit dans le GPX : trace non relevée sur le terrain, seule issue trouvée | oui |
| Cotation maximale | plafond de l'échelle SAC choisi dans le profil | oui |
| T{} | échelle de randonnée SAC (T1 à T6, `sac_scale` OSM) | oui |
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
| Pentes | carte des pentes IGN (couche `SLOPES.MOUNTAIN`) | oui |
| Coût | calque de la surface de coût du calcul, jargon du moteur | oui |
| Faible | bas de l'échelle de coût, légende | oui |
| Élevé | haut de l'échelle de coût, légende | oui |
| Bas | altitude la plus basse, légende | oui |
| Haut | altitude la plus haute, légende | oui |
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
| Valhalla indisponible | moteur de routage Valhalla absent, repli raster | oui |
| Tracé non vérifié sur le terrain, à relire avant de partir | avertissement au-dessus de l'export | oui |
| Export GPX | export au format GPX | oui |
| Export résultats | étape du calcul : écriture des résultats | oui |
| Zones de danger | zones tracées par l'utilisateur, pénalisées dans le calcul | oui |
| Dessiner zone | outil de dessin d'une zone | oui |
| Annuler dessin | outil de dessin d'une zone | oui |
| Crevasse | danger glaciaire, vocabulaire montagne | oui |
| Corniche | corniche de neige, vocabulaire montagne | oui |
| Chute de pierres | danger objectif, vocabulaire montagne | oui |
| Interdit | zone exclue du calcul | oui |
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
| Réinitialiser | interface courante | oui |
| Afficher le profil altimétrique | profil altimétrique, vocabulaire cartographique | oui |
| Masquer le profil altimétrique | profil altimétrique, vocabulaire cartographique | oui |
| Profil du marcheur | cotation, glacier et escalade acceptés ; distinct du profil altimétrique | oui |
| Avant la nuit | heure de départ qui fait arriver avant le coucher du soleil avec la durée prudente ; ne dit rien des dangers du terrain | oui |
| départ avant {} | suivi de l'heure, ligne « Avant la nuit » | oui |
| Photos IGN | orthophotographies IGN, prises d'avion | oui |
| Altitude du tracé | calque facultatif : le tracé du bleu clair au bleu foncé selon l'altitude | oui |
| 30 à 35° | classe du calque des pentes, légende officielle IGN | oui |
| 35 à 40° | classe du calque des pentes, légende officielle IGN | oui |
| 40 à 45° | classe du calque des pentes, légende officielle IGN | oui |
| Plus de 45° | classe du calque des pentes, légende officielle IGN | oui |
| Sentiers | tracé entièrement sur le réseau OpenStreetMap | oui |
| Hors sentier | tracé calculé sur le relief, sans sentier | oui |
| Sentiers et hors sentier | tracé mixte | oui |
| Sentiers reliés hors sentier | deux morceaux de réseau reliés à pied | oui |
| Hors profil | ce qui dépasse le profil du marcheur, avec la longueur | oui |
| hors profil | marque d'un itinéraire de la liste qui dépasse le profil | oui |
| même durée | écart nul avec le premier itinéraire de la liste | oui |
| km | position sur l'itinéraire depuis le départ | oui |
| Réglages modifiés depuis ce calcul | résultat périmé, à l'écran et dans le GPX | oui |
| Export GeoJSON | export au format GeoJSON | oui |
| Export GPX périmé | export d'un résultat calculé avec d'autres réglages | oui |
| Export GeoJSON périmé | export d'un résultat calculé avec d'autres réglages | oui |
| Double-clic pour terminer | outil de dessin d'une zone | oui |
| Supprimer {} | interface courante, texte d'accessibilité | oui |
| Supprimé : {} | bandeau après une suppression, avec le nom | oui |
| Rétablir | annule la suppression pendant 8 s | oui |
| Suppression impossible : {} | le serveur n'a pas supprimé, la ligne revient | oui |
| Fermer | interface courante | oui |
| Afficher le panneau | texte d'accessibilité | oui |
| Masquer le panneau | texte d'accessibilité | oui |
| Sérac | danger glaciaire, vocabulaire montagne | oui |
| Personnalisé | zone de type libre | oui |
| Multiplicateur de coût | facteur appliqué au temps de marche dans la zone, décrit dans le guide | oui |
| Crevasses du Géant | exemple de nom de zone (glacier du Géant) | oui |
| Hors du fond OpenStreetMap : Plan IGN | vue hors de l'emprise du fond préparé, l'IGN prend le relais | oui |
| OpenStreetMap | fond de carte tiré des sentiers du calcul | oui |
| Pas de relief 3D ici | vue 3D hors de l'emprise du relief préparé | oui |
| Fichier de carte absent du serveur | fond ou relief pas encore fabriqué | oui |
| Sources | fenêtre des données utilisées et de leurs licences | oui |
| © OpenStreetMap | mention demandée par la licence ODbL | oui |
| © IGN | mention demandée par la licence Etalab | oui |
| Sentiers et obstacles | usage d'OpenStreetMap, fenêtre Sources | oui |
| Relief, glaciers, occupation du sol, espaces protégés, fonds de carte | usage des données IGN, fenêtre Sources | oui |
| Occupation du sol hors de France | usage de WorldCover, fenêtre Sources | oui |
| Espaces protégés en Italie | contours Natura 2000 du ministère italien de l'Environnement (MASE), fenêtre Sources | oui |
| Relief à 30 m | usage de Copernicus GLO-30, fenêtre Sources | oui |
| Sans cotation | sentier OSM sans `sac_scale`, légende du fond | oui |
| Glaciers hors de France | usage de RGI 7.0, fenêtre Sources | oui |
| Recherche de lieu | usage de Nominatim, fenêtre Sources | oui |
| Données : contributeurs d'OpenStreetMap (ODbL), IGN, ESA WorldCover, Copernicus GLO-30, RGI 7.0 | crédit écrit dans les GPX | oui |
| Introuvable sur le serveur | erreur 404 | oui |
| Demande trop volumineuse | erreur 413 | oui |
| Saisie refusée par le serveur | erreur 422 sans détail | oui |
| Serveur occupé, réessayer dans une minute | erreur 429, file de calcul pleine | oui |
| Serveur injoignable. Vérifier qu'il est lancé, puis réessayer | serveur arrêté ou réseau coupé | oui |
| Erreur du serveur. Réessayer plus tard | erreur 500 sans détail | oui |
| Calcul perdu, le serveur a redémarré. Relancer le calcul | calcul inconnu du serveur | oui |
| Demande refusée par le serveur | adresse ou méthode refusée | oui |
| Zone affichée trop grande | calque demandé sur une vue trop large | oui |
| Zone affichée invalide | calque demandé sur une vue sans surface | oui |
| Tracé refusé par le serveur | tracé fourni illisible, sans détail | oui |
| Réponse du serveur illisible. Réessayer plus tard | réponse qui ne suit pas le contrat | oui |
| Calcul annulé | calcul arrêté côté serveur | oui |
| Cette partie de l'écran n'a pas pu s'afficher | erreur d'affichage limitée à un bloc | oui |
| Recharger la page | interface courante | oui |
| Relief | couche du calcul : modèle de terrain | oui |
| Pente | couche du calcul : pente du terrain | oui |
| Réseau de sentiers | couche du calcul : sentiers reliés, OpenStreetMap | oui |
| Obstacles OSM | couche du calcul : falaises, cours d'eau, voies rapides | oui |
| Tronçons | couche du calcul : itinéraire décrit par morceaux | oui |
| Raccords | couche du calcul : du point demandé au sentier | oui |
| Zones | couche du calcul : zones de danger tracées | oui |
| Espaces protégés | couche du calcul : réserves et parcs | oui |

## Textes du serveur

Envoyés par le backend et affichés tels quels. `{}` tient la place d'une valeur calculée. Relevé : `python backend/scripts/list_server_texts.py`.

| terme affiché | assise | relu |
|---|---|---|
| occupation du sol | mot inséré dans un avertissement | oui |
| glaciers | mot inséré dans un avertissement | oui |
| sentiers OSM | mot inséré dans un avertissement | oui |
| obstacles OSM | mot inséré dans un avertissement | oui |
| segments enregistrés | mot inséré dans un avertissement | oui |
| zones personnelles | mot inséré dans un avertissement | oui |
| espaces protégés | mot inséré dans un avertissement | oui |
| une partie du relief | mot inséré dans un avertissement | oui |
| raccords au sentier | mot inséré dans un avertissement | oui |
| traces GPX | mot inséré dans un avertissement | oui |
| durée et ensoleillement | mot inséré dans un avertissement | oui |
| crevasse | mot inséré dans un avertissement | oui |
| sérac | mot inséré dans un avertissement | oui |
| corniche | mot inséré dans un avertissement | oui |
| chute de pierres | mot inséré dans un avertissement | oui |
| janvier | mois, dans l'avertissement de neige | oui |
| février | mois, dans l'avertissement de neige | oui |
| mars | mois, dans l'avertissement de neige | oui |
| avril | mois, dans l'avertissement de neige | oui |
| mai | mois, dans l'avertissement de neige | oui |
| juin | mois, dans l'avertissement de neige | oui |
| juillet | mois, dans l'avertissement de neige | oui |
| août | mois, dans l'avertissement de neige | oui |
| septembre | mois, dans l'avertissement de neige | oui |
| octobre | mois, dans l'avertissement de neige | oui |
| novembre | mois, dans l'avertissement de neige | oui |
| décembre | mois, dans l'avertissement de neige | oui |
| Pente de plus de {}° : {} m au total, {} m d'affilée, {}° au plus raide | avertissement ou motif du calcul | oui |
| {} km sans cotation connue{} | avertissement ou motif du calcul | oui |
| Altitude inconnue sur {} km : durée et dénivelé sous-estimés | avertissement ou motif du calcul | oui |
| Relief à 30 m sur {} km, moins précis{} | avertissement ou motif du calcul | oui |
| Hors sentier en espace protégé : {} | avertissement ou motif du calcul | oui |
| Sentiers et moteur d'itinéraire de dates différentes : résultat à vérifier | avertissement ou motif du calcul | oui |
| Passe dans vos zones : {} | avertissement ou motif du calcul | oui |
| Glacier sur {} km, contours {}. Crevasses non connues | avertissement ou motif du calcul | oui |
| Calcul fait sans : {} (source indisponible) | avertissement ou motif du calcul | oui |
| Contrôle du profil incomplet : {}{} | avertissement ou motif du calcul | oui |
| Aucun itinéraire sur sentiers dans votre profil. Itinéraire hors profil : {} | avertissement ou motif du calcul | oui |
| Alternative hors profil : {} | avertissement ou motif du calcul | oui |
| Aucun itinéraire hors sentier dans votre profil. Itinéraire hors profil : {} | avertissement ou motif du calcul | oui |
| Départ ou arrivée hors de la carte des sentiers : calcul hors sentier | avertissement ou motif du calcul | oui |
| {} : cette partie n'est pas tracée | avertissement ou motif du calcul | oui |
| Pas de Lidar HD IGN sur cette zone : relief Copernicus 30 m, bien moins détaillé | avertissement ou motif du calcul | oui |
| Zones ignorées, contour illisible : {}. À redessiner | avertissement ou motif du calcul | oui |
| Aucun itinéraire dans votre profil. Itinéraire hors profil : {} | avertissement ou motif du calcul | oui |
| Itinéraire calculé mais non enregistré | avertissement ou motif du calcul | oui |
| Le modèle de terrain IGN est indisponible pour le moment. Réessayer plus tard | erreur de l'API | oui |
| Une source de données est indisponible pour le moment. Réessayer plus tard | erreur de l'API | oui |
| Données de terrain manquantes sur le serveur | erreur de l'API | oui |
| Le routage sur sentiers est indisponible pour le moment | erreur de l'API | oui |
| Point de départ ou d'arrivée hors de la zone de calcul | erreur de l'API | oui |
| Erreur interne du calcul | erreur de l'API | oui |
| Aucun itinéraire trouvé entre ces deux points | erreur de l'API | oui |
| La recherche de lieu est indisponible pour le moment. Réessayer plus tard | erreur de l'API | oui |
| Demande de calcul refusée | erreur de l'API | oui |
| Contours des glaciers indisponibles pour le moment | erreur de l'API | oui |
| Relecture des traces impossible, voir le journal du serveur | erreur de l'API | oui |
| nom | champ nommé dans un refus de saisie | oui |
| type de zone | champ nommé dans un refus de saisie | oui |
| multiplicateur | champ nommé dans un refus de saisie | oui |
| contour de la zone | champ nommé dans un refus de saisie | oui |
| départ | champ nommé dans un refus de saisie | oui |
| arrivée | champ nommé dans un refus de saisie | oui |
| mois | champ nommé dans un refus de saisie | oui |
| nombre d'itinéraires | champ nommé dans un refus de saisie | oui |
| cotation | champ nommé dans un refus de saisie | oui |
| Demande refusée : elle ne vient pas de l'application | demande refusée par l'API | oui |
| la zone doit être un polygone | saisie refusée par l'API | oui |
| coordonnées de la zone illisibles | saisie refusée par l'API | oui |
| zone trop détaillée, {} sommets au plus | saisie refusée par l'API | oui |
| coordonnées de la zone inversées, la longitude vient en premier | saisie refusée par l'API | oui |
| zone hors des Alpes et de la France | saisie refusée par l'API | oui |
| zone sans surface | saisie refusée par l'API | oui |
| type de zone inconnu, attendu : {} | saisie refusée par l'API | oui |
| cotation T{} inconnue, attendu T1 à T6 | saisie refusée par l'API | oui |
| latitude {} hors plage [{}, {}] | saisie refusée par l'API | oui |
| longitude {} hors plage [{}, {}] | saisie refusée par l'API | oui |
| résolution {} inconnue, attendu : {} | saisie refusée par l'API | oui |
| mois {} inconnu, attendu 1 à 12 | saisie refusée par l'API | oui |
| {} variantes au plus | saisie refusée par l'API | oui |
| contour de la zone illisible | saisie refusée par l'API | oui |
| Départ et arrivée trop éloignés pour un calcul hors sentier : rapprocher les deux points | zone de calcul trop grande | oui |
| Zone trop grande à {} m : essayer une résolution plus grossière, ou la laisser vide pour un choix automatique | zone de calcul trop grande | oui |
| Trace dessinée sur {} km, non relevée sur le terrain | avertissement ou motif du calcul | oui |
| Index des traces illisible | message de l'import des traces | oui |
| Entrée {n} refusée : type ou fichier absent ou inconnu | message de l'import des traces | oui |
| {file} : refusée, champ manquant ({fields}) | message de l'import des traces | oui |
| {file} : refusée, trace de ski. Le calcul se fait à pied | message de l'import des traces | oui |
| {file} : refusée, trace d'hiver. Le calcul suppose un terrain sans neige | message de l'import des traces | oui |
| {file} : refusée, valeur inconnue ({fields}) | message de l'import des traces | oui |
| {file} : refusée, fichier GPX absent, vide ou illisible | message de l'import des traces | oui |
| {file} : trace coupée en {n} morceaux, il manque des points entre eux | message de l'import des traces | oui |
| {file} : extrémité à {m} m de {other}, pas raccordée. Il faut {limit} m au plus | message de l'import des traces | oui |
| {file} : poids {value} ramené à {used} (bornes {low} à {high}) | message de l'import des traces | oui |
| Trace dessinée | légende du tracé en pointillé | oui |
| {} m de haut | dénivelé d'un ressaut de plus de 55° | oui |
| une falaise | obstacle nommé quand rien ne passe | oui |
| un cours d'eau, un lac ou une voie rapide | obstacle nommé quand rien ne passe | oui |
| une pente trop raide | obstacle nommé quand rien ne passe | oui |
| un glacier | obstacle nommé quand rien ne passe | oui |
| un espace où le hors sentier est interdit, ou au relief mal connu | obstacle nommé quand rien ne passe | oui |
| une zone interdite | obstacle nommé quand rien ne passe | oui |
| un relief inconnu | obstacle nommé quand rien ne passe | oui |
| détail par tronçon | avertissement ou motif du calcul | oui |
| Hors sentier plus raide que votre profil sur {} m, {}° au plus raide | avertissement ou motif du calcul | oui |
| Neige probable en {} dès {} m, sur {} du tracé. Le calcul suppose un terrain sec | avertissement ou motif du calcul | oui |
| Sentier | nom de tronçon dans le GPX | oui |
| Trace GPX | nom de tronçon dans le GPX | oui |
| Via ferrata | nom de tronçon dans le GPX | oui |
| OSM | nom de tronçon dans le GPX | oui |
| bibliothèque | nom de tronçon dans le GPX | oui |
| calculé | nom de tronçon dans le GPX | oui |
| tracé fourni | nom de tronçon dans le GPX | oui |
| randonnée | nom de tronçon dans le GPX | oui |
| alpinisme | nom de tronçon dans le GPX | oui |
| fichier GPX refusé | saisie refusée par l'API | oui |
| fichier GPX sans tracé | erreur de l'API | oui |
| tracé hors des Alpes et de la France | saisie refusée par l'API | oui |
| tracé trop court | saisie refusée par l'API | oui |
| fichier GPX illisible | saisie refusée par l'API | oui |
| Calcul inconnu ou expiré | erreur de l'API | oui |
| Calque indisponible pour ce calcul | saisie refusée par l'API | oui |
| Itinéraire introuvable | erreur de l'API | oui |
| Itinéraire enregistré sans tracé | erreur de l'API | oui |
| Emprise trop grande, {} degrés de côté au plus | saisie refusée par l'API | oui |
| Zone introuvable | erreur de l'API | oui |
| Rien à mettre à jour | erreur de l'API | oui |
| Trace introuvable | erreur de l'API | oui |
| Fichier GPX introuvable | erreur de l'API | oui |
| Saisie refusée : {} | saisie refusée par l'API | oui |
| Emprise invalide, attendu : xmin,ymin,xmax,ymax | saisie refusée par l'API | oui |
| coordonnées du tracé illisibles | saisie refusée par l'API | oui |
| donner gpx ou line, un seul des deux | saisie refusée par l'API | oui |
