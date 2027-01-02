# Termes affichés

Les textes affichés vivent dans `frontend/src/locales/` (`fr.json` pour le premier écran, `fr.more.json` pour ceux chargés à la demande) et chacun a une ligne ici, avec d'où vient le terme. `{}` tient la place d'une valeur. `npm run check:terms` (job frontend de la CI) échoue sur un texte sans ligne, sur une chaîne écrite en dur dans le code et sur une clé que rien n'affiche. Nombres, unités et noms propres listés plus bas sont admis. `node scripts/check-ui-terms.mjs --list` donne le relevé complet.

Chaque code que le serveur envoie seul (erreur, étape, couche, motif) a sa phrase dans `fr.json`, sinon le contrôle échoue aussi.

Un nouveau texte d'interface entre au registre avec son assise avant d'être affiché. Une entrée marquée « à corriger » ou « à revoir » fait échouer le contrôle, comme les mots « sûr », « optimal » et « vérifié » (« non vérifié » est permis).

La colonne « relu » indique que le libellé et son assise ont été relus. Dernière relecture complète, interface, serveur, export et guide : 1er janvier 2027.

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
| Recherche | interface courante (recherche en cours) | oui |
| Calculer | interface courante | oui |
| Calcul en cours | interface courante | oui |
| Historique | interface courante (calculs sauvegardés) | oui |
| Chargement | interface courante | oui |
| Aucune | interface courante (aucune variante) | oui |
| Aucune zone | interface courante | oui |
| Annuler | interface courante | oui |
| Valider | interface courante | oui |
| Nom | interface courante (nom d'une zone) | oui |
| Type | interface courante (type de zone) | oui |
| Nouvelle zone | interface courante | oui |
| Distance | grandeur de l'itinéraire | oui |
| D+ | dénivelé positif, usage montagne courant | oui |
| D- | dénivelé négatif, usage montagne courant | oui |
| Altitude | grandeur géographique, calque et infobulle du profil | oui |
| Durée | durée écoulée, pauses comprises : la moitié des sorties tombe dans la fourchette | oui |
| {} à {} | fourchette, bornes comprises | oui |
| Durée prudente | durée que neuf sorties sur dix ne dépassent pas | oui |
| Glacier | surface glaciaire, ligne de résultat et option du profil | oui |
| Glaciers | calque et légende des contours glaciaires (BD TOPO, RGI 7.0) | oui |
| Escalade et via ferrata | option du profil, ways OSM `via_ferrata` et passages d'escalade | oui |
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
| T{} | échelle de randonnée SAC (T1 à T6, `sac_scale` OSM) | oui |
| F | cotation alpine française, facile | oui |
| PD | cotation alpine française, peu difficile | oui |
| AD | cotation alpine française, assez difficile | oui |
| D | cotation alpine française, difficile | oui |
| TD | cotation alpine française, très difficile | oui |
| ED | cotation alpine française, extrêmement difficile | oui |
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
| Bon à savoir | alerte de la fiche | oui |
| {} passages raides | alerte de la fiche | oui |
| {} autres passages raides | alerte de la fiche | oui |
| km {} à {} | alerte de la fiche | oui |
| Trace relevée sur le terrain | légende | oui |
| Trace dessinée à la main | légende | oui |
| Parcours | passage de la fiche | oui |
| Trace en partie dessinée | passage de la fiche | oui |
| {} {} à {} | passage de la fiche | oui |
| Sur glacier | passage de la fiche | oui |
| Relevée sur le terrain | bulle d'un calque | oui |
| Dessinée à la main | bulle d'un calque | oui |
| Ajoutée le {} | bulle d'un calque | oui |
| Source : {} | bulle d'un calque | oui |
| Sans cotation sur {} | alerte de la fiche | oui |
| Plus raide que ton niveau sur {} | alerte de la fiche : hors sentier au-delà de la pente du niveau, trop court pour sortir du profil | oui |
| Pente de plus de 45° sur {} | alerte de la fiche : ressauts de moins de 15 m, sans ligne à eux | oui |
| {}° au plus raide, km {} | alerte de la fiche | oui |
| km {} sur une trace dessinée | alerte de la fiche | oui |
| Route ou piste | passage de la fiche | oui |
| trace dessinée | origine d'un tronçon | oui |
| Alertes | alerte de la fiche | oui |
| Aucun itinéraire dans ton profil : {} | alerte de la fiche | oui |
| Hors de ton profil : {} | alerte de la fiche | oui |
| Partir avant {} | alerte de la fiche | oui |
| Départ trop tardif : partir avant {} | alerte de la fiche | oui |
| Glacier sur {} | alerte de la fiche | oui |
| Neige probable sur {} | alerte de la fiche | oui |
| Terrain supposé sec. Cotations et durée d'été. Risque d'avalanche non évalué | sous l'alerte de neige : rien n'est corrigé pour la neige | oui |
| Bulletin d'avalanche | lien vers la page de Météo-France, son niveau n'est pas repris | oui |
| Trace dessinée sur {} | alerte de la fiche | oui |
| Relief à 30 m sur {} | alerte de la fiche | oui |
| Hors sentier calculé sur {} | alerte de la fiche | oui |
| Espace protégé | alerte de la fiche | oui |
| Sentiers de plus d'un an : {} | alerte de la fiche | oui |
| Contours du glacier : {} | alerte de la fiche | oui |
| Crevasses non connues | alerte de la fiche | oui |
| Non relevée sur le terrain | alerte de la fiche | oui |
| Non vérifié sur le terrain | hors sentier calculé : personne n'a relevé cette ligne | oui |
| Sentiers demandés par le gestionnaire | alerte de la fiche | oui |
| Hors sentier réservé à l'alpinisme | alerte de la fiche | oui |
| Espaces protégés inconnus | alerte de la fiche, hors du périmètre des espaces connus | oui |
| Relief incomplet | alerte de la fiche, dalles Lidar que l'IGN n'a pas | oui |
| Sentiers inconnus ici, durée comptée hors sentier | alerte de la fiche, couche des sentiers absente | oui |
| Dangers non évalués | dangers objectifs (pierres, crevasses, avalanches), jamais évalués par l'app | oui |
| Passage clé | passage clé : endroit le plus difficile d'une course, vocabulaire montagne | oui |
| pente à {}° | alerte de la fiche | oui |
| km {} sur OpenStreetMap | alerte de la fiche | oui |
| km {} sur une trace relevée | alerte de la fiche | oui |
| km {}, calculé sur le relief | alerte de la fiche | oui |
| km {} du fichier fourni | alerte de la fiche | oui |
| km {} | alerte de la fiche | oui |
| Sentiers du {} | ligne permanente de la fiche | oui |
| Conditions du massif | lien vers les fiches de l'office de haute montagne de Chamonix | oui |
| Secours | secours : 112, numéro d'urgence européen | oui |
| Fond de carte | fond de carte | oui |
| IGN | fond de carte | oui |
| Photos | fond de carte | oui |
| Recalculer | interface courante | oui |
| Réessayer | interface courante | oui |
| Enregistrer | interface courante | oui |
| Enregistrement | interface courante | oui |
| Izardo propose un itinéraire sans voir l'état du terrain. Regarde-le bien avant de partir, et fais demi-tour si tu as un doute | accord donné en validant la fenêtre du niveau | oui |
| Le relief IGN est indisponible pour le moment. Réessayer plus tard | erreur du serveur, traduite | oui |
| Relief manquant sur le serveur | erreur du serveur, traduite | oui |
| Le calcul sur sentiers est indisponible pour le moment | erreur du serveur, traduite | oui |
| Exporter | export | oui |
| Exporter quand même | export | oui |
| Mois | saisie | oui |
| Départ vers | saisie | oui |
| Autres itinéraires | saisie | oui |
| Pente maximale hors sentier | réglage du profil, `max_slope_deg` | oui |
| Selon le niveau | pente tirée de la cotation maximale | oui |
| Hauteur des ressauts | réglage du profil, `max_step_m` ; ressaut : court passage plus raide, mot des topos | oui |
| Aucun | aucun ressaut admis | oui |
| Rester sur les sentiers | réglage du profil, `stay_on_trails` | oui |
| Éviter le glacier | réglage du profil en alpinisme, `avoid_glacier` | oui |
| Allure | réglage du profil, `pace` | oui |
| Lente | allure x 0,8 | oui |
| Normale | allure du modèle | oui |
| Rapide | allure x 1,25, durée prudente inchangée | oui |
| Neige sur place | ce que le marcheur sait du terrain, `conditions` | oui |
| Je ne sais pas | valeur d'office : règle par mois, et image si un jour est donné | oui |
| Terrain sec | plus d'alerte neige hors glacier, sauf neige vue | oui |
| Névés | plaques de neige qui restent, mot des topos ; neige signalée plus bas | oui |
| Jour (facultatif) | jour de la sortie, dans les 15 jours seulement | oui |
| Donne un jour pour voir la neige relevée par satellite, valable quelques jours. | dit à quoi sert le jour et sa limite, demande de l'auteur | oui |
| Neige vue {} sur {} | image Sentinel-2, jour de l'image et longueur | oui |
| Pas de neige vue {} | aucune neige sur la partie visible du tracé, jour de l'image | oui |
| Neige relevée par satellite {} | jour de l'image utilisée | oui |
| Pas d'image de neige pour ce jour | repli sur la règle par mois | oui |
| Neige vue par satellite | usage de Sentinel-2, fenêtre des sources | oui |
| données modifiées | mention demandée par Copernicus : la neige est calculée à partir des images | oui |
| Acclimaté à l'altitude | sans acclimatation, les durées hautes s'allongent au-dessus de 2 500 m | oui |
| Aucun lieu trouvé | saisie | oui |
| Choisir sur la carte | saisie | oui |
| Ton niveau en randonnée | niveau du marcheur | oui |
| Ton niveau en alpinisme | niveau du marcheur | oui |
| Difficulté maximale | plafond de l'échelle SAC choisi dans le niveau | oui |
| Aucun itinéraire enregistré | historique | oui |
| Passage raide, 45 à 55° | légende | oui |
| Passage raide, plus de 55° | légende | oui |
| Cotation des sentiers | légende | oui |
| Itinéraire | légende | oui |
| Passage écarté | légende | oui |
| Autre itinéraire | légende | oui |
| Du plus faible au plus élevé | légende | oui |
| Toucher la carte pour placer le départ | commande ou message de la carte | oui |
| Toucher la carte pour placer l'arrivée | commande ou message de la carte | oui |
| Carte | commande ou message de la carte | oui |
| Point du profil | commande ou message de la carte | oui |
| Zoom avant | commande ou message de la carte | oui |
| Zoom arrière | commande ou message de la carte | oui |
| 3D | commande ou message de la carte | oui |
| Remettre le nord en haut | commande ou message de la carte | oui |
| Coût du passage | surface de coût du calcul, mode développeur | oui |
| Traces de courses | courses de la bibliothèque GPX | oui |
| Difficulté des sentiers | couleur des sentiers du fond OSM selon leur cotation | oui |
| Trace relevée | trace GPX relevée sur le terrain | oui |
| Passage raide | passage de la fiche | oui |
| Pente jusqu'à {}° | passage de la fiche | oui |
| Pente inconnue | passage de la fiche | oui |
| Au km {} | passage de la fiche | oui |
| Tracé : {} | passage de la fiche | oui |
| Éviter ce passage | passage de la fiche | oui |
| Reprendre | passage de la fiche | oui |
| {}, km {} | passage de la fiche | oui |
| D+ {} m | bulle d'un calque | oui |
| {} km | bulle d'un calque | oui |
| Cotation {} | bulle d'un calque | oui |
| Profil | profil d'altitude | oui |
| Profil d'altitude | profil d'altitude | oui |
| pente | motif hors profil, dans la fiche | oui |
| Temps de calcul | fiche d'itinéraire | oui |
| hors de ton profil | fiche d'itinéraire | oui |
| Plus d'un jour de marche | fiche d'itinéraire | oui |
| Détail | fiche d'itinéraire | oui |
| Le premier proposé | fiche d'itinéraire | oui |
| Variante {} | fiche d'itinéraire | oui |
| Détails du calcul | fiche d'itinéraire | oui |
| Réglages | réglages | oui |
| Plus de réglages | réglages | oui |
| Agrandir la fiche | feuille de la fiche au téléphone | oui |
| Réduire la fiche | feuille de la fiche au téléphone | oui |
| trace relevée | origine d'un tronçon | oui |
| calculé sur le relief | origine d'un tronçon | oui |
| fichier fourni | origine d'un tronçon | oui |
| origine inconnue | origine d'un tronçon | oui |
| Préparation | étape du calcul | oui |
| Recherche des sentiers | étape du calcul | oui |
| Lecture des traces | étape du calcul | oui |
| Préparation du terrain | étape du calcul | oui |
| Lecture du relief | étape du calcul | oui |
| Calcul des pentes | étape du calcul | oui |
| Lecture du terrain | étape du calcul | oui |
| Lecture des glaciers | étape du calcul | oui |
| Lecture des sentiers | étape du calcul | oui |
| Comparaison des passages | étape du calcul | oui |
| Lecture des zones à éviter | étape du calcul | oui |
| Calcul du tracé | étape du calcul | oui |
| Contrôle du tracé | étape du calcul | oui |
| Trajet | saisie du trajet | oui |
| Modifier le trajet | saisie du trajet | oui |
| Revenir au résultat | saisie du trajet | oui |
| Inverser départ et arrivée | saisie du trajet | oui |
| Autre | zones à éviter | oui |
| Dessiner une zone | zones à éviter | oui |
| Toucher pour poser un coin, deux fois pour finir | zones à éviter | oui |
| Force de l'évitement | multiplicateur de coût d'une zone | oui |
| Zones à éviter | zones à éviter | oui |
| Relief 3D | relief de la carte en trois dimensions, cartographie | oui |
| Calques | couches superposées à la carte, cartographie web | oui |
| Pentes | carte des pentes IGN (couche `SLOPES.MOUNTAIN`) | oui |
| Traces | calque des traces GPX d'alpinisme | oui |
| Traces alpines | traces GPX d'alpinisme, légende | oui |
| Segments | calque des tronçons de terrain tirés des GPX | oui |
| Segments terrain | tronçons de terrain tirés des GPX, légende | oui |
| Activité | randonnée ou alpinisme, texte d'accessibilité | oui |
| Randonnée | marche en montagne, activité du calcul | oui |
| Alpinisme | course avec crampons, piolets, corde ; activité du calcul | oui |
| Tracé non vérifié sur le terrain, à relire avant de partir | avertissement au-dessus de l'export | oui |
| Export GPX | export au format GPX | oui |
| Crevasse | danger glaciaire, vocabulaire montagne | oui |
| Corniche | corniche de neige, vocabulaire montagne | oui |
| Chute de pierres | danger objectif, vocabulaire montagne | oui |
| Interdit | zone exclue du calcul | oui |
| Traces GPX | étape du calcul : traces GPX indexées | oui |
| Terminé | étape du calcul | oui |
| Réinitialiser | interface courante | oui |
| 30 à 35° | classe du calque des pentes, légende officielle IGN | oui |
| 35 à 40° | classe du calque des pentes, légende officielle IGN | oui |
| 40 à 45° | classe du calque des pentes, légende officielle IGN | oui |
| Plus de 45° | classe du calque des pentes, légende officielle IGN | oui |
| Sentiers | tracé entièrement sur le réseau OpenStreetMap | oui |
| Hors sentier | tracé calculé sur le relief, sans sentier | oui |
| même durée | écart nul avec le premier itinéraire de la liste | oui |
| km | position sur l'itinéraire depuis le départ | oui |
| Réglages modifiés depuis ce calcul | résultat périmé, à l'écran et dans le GPX | oui |
| Export GeoJSON | export au format GeoJSON | oui |
| Supprimer {} | interface courante, texte d'accessibilité | oui |
| Supprimé : {} | bandeau après une suppression, avec le nom | oui |
| Rétablir | annule la suppression pendant 8 s | oui |
| Suppression impossible : {} | le serveur n'a pas supprimé, la ligne revient | oui |
| Fermer | interface courante | oui |
| Sérac | danger glaciaire, vocabulaire montagne | oui |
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
| Passe dans tes zones : {} | avertissement ou motif du calcul | oui |
| Glacier sur {}, contours {}. Crevasses non connues | avertissement ou motif du calcul | oui |
| Cotations et durée d'été. Risque d'avalanche non évalué | description du GPX sur terrain enneigé | oui |
| Bulletin d'avalanche : {} | description du GPX sur terrain enneigé | oui |
| Espaces protégés inconnus sur {} du tracé : Izardo ne connaît que ceux du Mont-Blanc | avertissement ou motif du calcul | oui |
| Sentiers inconnus ici : durée calculée comme hors sentier | avertissement ou motif du calcul | oui |
| Relief incomplet : {} km² sur {} sans relief IGN, aucun hors sentier n'y est cherché | avertissement ou motif du calcul | oui |
| Dangers non évalués. Izardo propose un itinéraire sans voir l'état du terrain. Regarde-le bien avant de partir, et fais demi-tour si tu as un doute | début de la description du GPX, phrase validée avec le niveau | oui |
| Calcul fait sans : {} (source indisponible) | avertissement ou motif du calcul | oui |
| Contrôle du profil incomplet : {}{} | avertissement ou motif du calcul | oui |
| Aucun itinéraire sur sentiers dans ton profil. Itinéraire hors profil : {} | avertissement ou motif du calcul | oui |
| Alternative hors profil : {} | avertissement ou motif du calcul | oui |
| Aucun itinéraire hors sentier dans ton profil. Itinéraire hors profil : {} | avertissement ou motif du calcul | oui |
| Départ ou arrivée hors de la carte des sentiers : calcul hors sentier | avertissement ou motif du calcul | oui |
| {} : cette partie n'est pas tracée | avertissement ou motif du calcul | oui |
| Pas de Lidar HD IGN sur cette zone : relief Copernicus 30 m, bien moins détaillé | avertissement ou motif du calcul | oui |
| Zones ignorées, contour illisible : {}. À redessiner | avertissement ou motif du calcul | oui |
| Aucun itinéraire dans ton profil. Itinéraire hors profil : {} | avertissement ou motif du calcul | oui |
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
| une falaise | obstacle nommé quand rien ne passe | oui |
| un cours d'eau, un lac ou une voie rapide | obstacle nommé quand rien ne passe | oui |
| une pente trop raide | obstacle nommé quand rien ne passe | oui |
| un glacier | obstacle nommé quand rien ne passe | oui |
| un espace où le hors sentier est interdit, ou au relief mal connu | obstacle nommé quand rien ne passe | oui |
| une zone interdite | obstacle nommé quand rien ne passe | oui |
| un relief inconnu | obstacle nommé quand rien ne passe | oui |
| Hors sentier raide | nom d'une variante : tracé calculé, plus rapide, mais qui grimpe à plus de 45° loin des sentiers | oui |
| détail par tronçon | avertissement ou motif du calcul | oui |
| Hors sentier plus raide que ton profil sur {} m, {}° au plus raide | avertissement ou motif du calcul | oui |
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
| pente maximale | nom de champ, saisie refusée par l'API | oui |
| hauteur des ressauts | nom de champ, saisie refusée par l'API | oui |
| allure | nom de champ, saisie refusée par l'API | oui |
| pente maximale de {}°, attendu {} à {}° | saisie refusée par l'API | oui |
| le glacier s'évite toujours, sauf en alpinisme avec glacier accepté | saisie refusée par l'API | oui |
| le {} | jour de l'image, dans la fiche | oui |
| {} {} | jour de l'image, dans l'alerte neige | oui |
| du {} au {} | jours des images, dans l'alerte neige | oui |
| Image satellite {}, valable quelques jours.{} Elle ne montre ni la dureté de la neige ni le risque d'avalanche. | avertissement du calcul, image Sentinel-2 | oui |
| Pas d'image de neige utilisable pour le {} : règle par altitude et par mois. | avertissement du calcul, repli | oui |
| sec | en-tête du GPX, terrain dit par le marcheur | oui |
| névés | en-tête du GPX, terrain dit par le marcheur | oui |
| {}, terrain : {}. | en-tête du GPX | oui |
| date | nom de champ, saisie refusée par l'API | oui |
| conditions du jour | nom de champ, saisie refusée par l'API | oui |
| la date n'est pas dans le mois demandé | saisie refusée par l'API | oui |
| Neige : données Copernicus Sentinel modifiées. | crédit du GPX, mention demandée par Copernicus | oui |
| donner gpx ou line, un seul des deux | saisie refusée par l'API | oui |
