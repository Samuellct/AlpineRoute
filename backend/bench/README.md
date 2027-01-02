# Banc de référence

Compare les itinéraires calculés par l'app à des traces humaines réelles, couple par couple, et vérifie des règles
absolues. Il répond à trois questions, dans trois tableaux séparés.

| tableau | question | règle |
|---|---|---|
| Validité | l'itinéraire respecte-t-il ce qu'il annonce ? | zéro échec, sauf ceux écrits d'avance avec leur raison dans `refset/expected.json` |
| Trajets témoins | les cas connus se passent-ils comme prévu ? | la valeur attendue de chacun est écrite dans `refset/witnesses.json` |
| Ressemblance | l'app passe-t-elle où passent les gens ? | taux de réussite comparé à celui de deux humains, par type de terrain |

| fichier | rôle |
|---|---|
| `refset/couples.json` | manifeste des couples : départ, arrivée, classe, source, licence des topos ; identifiant et classe seuls pour les traces non publiables ; aucune géométrie |
| `refset/control.json` | jeu de contrôle, jamais utilisé pour régler |
| `run_refset.py` | calcule les couples du cœur et les témoins avec l'app, écrit `results/latest.json` |
| `witnesses.py` | trajets témoins, avec et sans traces GPX |
| `metrics.py`, `criteria.py` | ressemblance, contrôles I1 à I10, danger, ouverture d'un type de terrain |
| `human.py` | taux de réussite entre deux humains, écrit `results/human.json` |
| `rules.py` | compare trois règles de choix sur les mêmes couples ; seul à lire le jeu de contrôle |
| `judge.py` | compare la mesure à la dernière version publiée et publie les tableaux ; lancé par la CI |
| `snow.py` | cale les altitudes de neige probable par mois, écrit `results/snow.json` |
| `snow_bulletins.py` | abaisse ces altitudes de novembre à avril d'après les bulletins de Météo-France, écrit `results/snow_bulletins.json` |
| `snow_image.py` | compare la neige vue par satellite à la règle par mois et aux sorties datées, écrit `results/snow_image.json` |
| `calibrate.py` | cale les vitesses du modèle sur les traces horodatées, écrit `results/calibration.json` |

Les traces restent hors du dépôt (licences camptocamp CC BY-NC-ND, VisuGPX sans licence) :
`ALPINEROUTE_REFSET_DIR`, par défaut `~/Documents/AlpineRoute-hors-depot/refset`. Les couples tirés
des traces de l'auteur sont dans `couples_prives.json` du même dossier. Pour les 38 couples tirés de traces
sans licence ouverte, `couples_tiers.json` garde ce qui les situe ou les date : départ, arrivée, date, durée, lien et
nom du fichier. Les deux sont fusionnés au lancement ; les résultats n'en gardent que l'identifiant et les chiffres.
Sans eux, le banc ne calcule que les topos, et le juge fonctionne quand même.

## Relancer

```powershell
docker start alpineroute-bench-valhalla
cd backend
conda run -n alpineroute python -m bench.run_refset             # mesure, environ 10 min à trois processus
conda run -n alpineroute python -m bench.judge                  # verdict local
conda run -n alpineroute python -m bench.run_refset --baseline  # nouvelle référence, après accord
docker stop alpineroute-bench-valhalla
```

Le banc interroge toujours le Valhalla du port 8012, jamais celui de l'app, et travaille sur une copie de
`data/alpineroute.db`. Ce second moteur lit les tuiles de l'app en lecture seule, donc les mêmes sentiers. Pour le créer :

```bash
docker create --name alpineroute-bench-valhalla -p 127.0.0.1:8012:8002 -v <dossier valhalla>:/custom_files:ro \
  --entrypoint valhalla_service <image du compose> /custom_files/valhalla.json 4
```

 Un essai sur quelques couples se fait avec `--ids REF-001 REF-002 --out essai.json`.

La mesure porte cinq empreintes : le code (calcul et banc), l'édition de données, les tuiles, la bibliothèque GPX et
les segments en base. Si l'une a changé depuis, elle est périmée et le juge échoue. Il refuse aussi de comparer deux
mesures faites sur des données différentes.

## Lire le résultat

**Validité.** L'origine de chaque tronçon (réseau OSM, trace GPX, hors sentier, via ferrata) vient du calcul. La pente
(I5) et le danger ne sont jugés que hors sentier. Un sentier plus difficile que le profil compte comme du hors-sentier,
et longer un sentier à quelques mètres ne donne aucune exemption. I6 (glacier) et I10 (cotation, via ferrata)
comptent les mètres hors profil d'un itinéraire donné comme dans le profil : ils restent à zéro.

**Dangereux** : plus de 20 m au-delà de la pente du profil (40 m en alpinisme, où un ressaut court est admis), ou
5 m à plus de 60°. Un couple ne ferme un type de terrain que si la trace humaine fait mieux au même endroit.
L'ancien drapeau, sentiers compris, reste affiché à côté le temps d'une version.

**Ressemblance.** Un couple réussit si 80 % du tracé et 80 % de la trace sont à moins de 60 m l'un de l'autre. Le type
de terrain vient de la trace humaine : moins de 10 % à plus de 30 m d'un sentier (sentier), 10 à 30 % (mixte), 30 % et
plus (hors sentier). Deux humains qui relient les mêmes points ne réussissent pas toujours non plus : `human.py`
mesure ce taux, avec un intervalle qui tire les traces et non les paires. Un type s'ouvre avec 30 couples, zéro échec
de validité, zéro danger que l'humain n'a pas pris, et une borne basse au-dessus de la borne basse humaine moins
10 points. Un seuil marqué d'une étoile vient d'un intervalle trop large pour filtrer quoi que ce soit.

**Contre la version d'avant.** Le juge nomme les couples gagnés et perdus. Il échoue si plus de couples sont perdus que
gagnés, si un couple s'éloigne de plus de moitié, sort du profil ou devient plus dangereux, ou si un test des signes
sur les écarts de plus de 50 m dit que l'ensemble recule. Le reste est listé sous « A regarder ». Un recul voulu s'écrit
d'avance dans `refset/expected.json`, clé `recul`, avec sa raison : il est alors signalé sans faire échouer.

REF-062, REF-066 et REF-067 débordent de l'édition de données : ce sont les seuls couples qui passent par l'accroche simple au sentier et par le
seuil de détour en distance.

Avant de mesurer un couple, toute trace de la bibliothèque GPX qui couvre plus de 30 % de sa longueur est retirée :
sinon l'app pourrait réussir en recopiant la réponse.

## Jeu de contrôle

167 couples tirés de topos camptocamp sous CC BY-SA 3.0 (69 sur sentier, 30 mixtes, 68 hors sentier), choisis sans
regarder un seul itinéraire de l'app. Un même topo peut en donner plusieurs : 41, 21 et 43 topos selon le type. Il
sert à confirmer un changement réglé sur le cœur du jeu.

Il se lit **une seule fois par version majeure**, quand plus rien n'est à régler :
`python -m bench.rules --previous <backend de l'ancienne version> --open-sealed-control`. Chaque ligne s'écrit dans un journal
dès qu'elle sort : une panne se reprend avec la même commande. Une seconde lecture est refusée, car régler d'après lui en ferait
un jeu ordinaire. Le résultat se publie même s'il déçoit.

Cible de la version 4, lue sur ce jeu : 50 % de réussites sur sentier, 40 % en mixte, 30 % hors sentier, soit environ
les trois quarts du taux entre humains. Lue le 2026-12-30 : 63 %, 29 % et 8 %, détail dans [results/control.md](results/control.md).

Il se reconstruit avec `python -m bench.refset_tools control --fetch` (topos à 3 s d'intervalle). Écartés : tracés
dessinés (plus de 20 % de la longueur en segments droits de plus de 100 m), traces déjà connues à plus de 85 %, points
hors du relief à 1 m.

## Calibration

`python -m bench.calibrate` (30 s) découpe les traces listées dans `traces_horodatees.json` (dossier des
traces, hors dépôt) en tronçons de 50 m et donne chaque réglage avec un intervalle à 95 %, tiré par trace. Un test vérifie que
les valeurs en place dans `config.py` sont celles du fichier et qu'une valeur hors intervalle porte une note.

## Neige probable

`python -m bench.snow fetch` lit des sorties datées du massif sur camptocamp, une toutes les 2 s (une heure en tout), dans
`ALPINEROUTE_SNOW_DIR`. `python -m bench.snow fit` en tire une altitude par mois : 1 200 sorties pour caler, 600 autres,
jamais lues avant, pour vérifier. Les textes ne sont pas publiés, seuls les comptes le sont.

Le seuil d'un mois signale toute la neige rapportée par neuf sorties sur dix. Choix d'auteur : d'un mois à l'autre il ne
monte pas de plus de 500 m, car sans ski les sorties de juin et d'octobre disent mal où la neige commence.

| sorties de contrôle | avec neige | neige signalée | disant « sans neige » | fausses alertes |
|---|---|---|---|---|
| toute l'année | 304 | 98,8 % | 45 | 56 % |
| juin à septembre | 66 | 99,1 % | 8 | 46 % |
| mai, octobre, novembre | 82 | 97,9 % | 12 | 44 % |

En été ces taux ne prouvent presque rien : les sorties montent à 3 600 m en médiane et un seuil fixe à 2 000 m ferait aussi bien.
En hiver les sorties, surtout à ski, placent la neige trop haut. `python -m bench.snow_bulletins fit` abaisse donc chaque
mois au premier quart des limites nord de 95 bulletins (2020 à 2026). Jugée sur les années qu'elle n'a pas lues, la neige
commence plus bas que la règle dans 9 bulletins sur 42 et 5 sur 53, contre 30 et 33 avant. Le prix : 70 % de fausses
alertes sur les sorties sans neige, calage et contrôle réunis, contre 56 %.

La règle est prudente : elle dit où chercher la neige, pas qu'il y en a. Une sortie qui n'en parle pas n'est jamais
comptée comme « sans neige », ce qui laisse peu de sorties pour mesurer les fausses alertes. Une sortie qui parle de neige
sans dire où compte pour son point haut.

## Licences du jeu

Chaque couple porte `publiable` dans `refset/couples.json`, et sa licence s'il l'est. Seul le jeu publiable peut
un jour sortir du PC (banc de confiance publié, calibration du produit).

| source | licence | publiable | usage |
|---|---|---|---|
| itinéraires de topo camptocamp | CC BY-SA 3.0 | oui | partage à l'identique, attribution camptocamp.org |
| sorties camptocamp | CC BY-NC-ND 3.0 | non | mesure interne seulement, aucune adaptation |
| VisuGPX | aucune trouvée | non | mesure interne seulement |
| traces GPS publiques OSM | non vérifiée | non | mesure interne seulement |
| traces COROS de l'auteur | accord de l'auteur, calibration seulement | non | hors produit, hors dépôt |

Ajouter des couples : `python -m bench.refset_tools c2c` (topos CC BY-SA, départ et arrivée en
France) ou `python -m bench.refset_tools coros` (FIT de `ALPINEROUTE_COROS_DIR`).
