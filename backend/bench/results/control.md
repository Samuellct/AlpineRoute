# Jeu de contrôle, lecture de la version 4

Mesure du 2026-12-30T18:12:15, 167 couples. Reussites, intervalle a 95 %.

| terrain | cible | avant | arbitre | arbitre et hors sentier |
|---|---|---|---|---|
| sentier | 50 % | 47 / 83 (57 %, 46 a 67) | 52 / 83 (63 %, 52 a 72) | 51 / 83 (61 %, 51 a 71) |
| mixte | 40 % | 7 / 24 (29 %, 15 a 49) | 7 / 24 (29 %, 15 a 49) | 7 / 24 (29 %, 15 a 49) |
| hors sentier | 30 % | 5 / 59 (8 %, 4 a 18) | 5 / 60 (8 %, 4 a 18) | 6 / 60 (10 %, 5 a 20) |
| total | - | 59 / 166 (36 %, 29 a 43) | 64 / 167 (38 %, 31 a 46) | 64 / 167 (38 %, 31 a 46) |
| controles de validite en echec | 0 | 17 | 14 | 14 |
| plus dangereux que l'humain | 0 | 5 | 3 | 3 |
| ne calcule pas | 0 | 1 | 0 | 0 |
| secondes par calcul | - | 7.2 | 9.1 | 12.5 |

De « avant » a « arbitre » : 64 traces changent, 18 plus pres de la trace humaine de plus de 50 m, 7 plus loin (test des signes, p = 0.043).

De « arbitre » a « arbitre et hors sentier » : 7 traces changent, 2 plus pres de la trace humaine de plus de 50 m, 4 plus loin (test des signes, p = 0.688).

Règles : « avant » est le choix de la version 2.12.0, le même depuis la 2.8.0. Un couple (CTL-105) n'a pas pu être calculé avec elle,
fichier de cache verrouillé : même réussi, il ne changerait pas le verdict.

Verdict : l'arbitre est livré. Le hors sentier toujours comparé en alpinisme reste éteint : quatre tracés s'éloignent
de la trace humaine, deux s'en rapprochent. Cible atteinte sur sentier, manquée en mixte et hors sentier.

Validité : 14 couples en échec avec l'arbitre, 13 l'étaient déjà avant pour la même raison et le dernier est CTL-105. Pente au-delà du profil dans un
raccord (I5, cinq couples), raccord non tracé hors du relief de l'édition (I2, cinq), détour (I7, quatre).

**Correction du 2027-01-02.** Pour I5, le banc lisait la pente tous les 5 m à une abscisse trop courte dans les lacets : le hors sentier
glissait de quelques mètres, parfois sur un morceau de sentier. La lecture tous les mètres, presque sans décalage, donne un autre
chiffre pour deux couples. CTL-012 a 14 m trop raides d'affilée, et non 31 : sous les 20 m tolérés, son échec était sans doute faux.
CTL-098 en a 23, et non 10 : un échec sans doute manqué. Les itinéraires et les réussites ne changent pas. Le jeu n'a pas été
recalculé, `control.json` garde les valeurs d'origine.
