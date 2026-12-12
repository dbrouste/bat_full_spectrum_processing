# Nycto — choix de crête sur quatre pas

Les quatre variantes corrigent géométriquement le même chirp, **203**, sur les 33 divergences confirmées. Elles déclenchent aussi un ou deux signaux de régression parmi les 82 négatifs. Les résultats justifient une nouvelle revue ciblée. Le tracker active la règle uniquement sur demande.

## T01 — Localisation et filiation

Le WAV Nycto a été redétecté en Adaptive V4, puis intégralement modélisé (136 détections, 116 trajectoires finales après fusion). Le rejeu de la baseline retrouve les 115 trajectoires finales de la calibration à une tolérance numérique absolue de 1e-7 sur les coordonnées d'origine. Le traitement utilise Bat Acoustic Analyser à la révision `0c577a6`, tolérance de simplification de 4 kHz, 12 points, erreur de pic de .3 kHz.

Pour les 33 positifs, la filiation entre l'appariement brut sauvegardé et la trajectoire finale donne 32 détecteurs identiques et un membre d'une fusion. Pour le chirp manuel 98, le détecteur 98 est absorbé dans la trajectoire 99. Le rejeu instrumenté conserve la trajectoire discrète DP, la courbe dense renvoyée par le modèle, la courbe simplifiée avant fusion et la courbe finale. Le brut sauvegardé désigne la courbe renvoyée par le tracker lors du rejeu historique, avec une convention de seed qui peut différer de celle de l'Analyseur.

On applique V2 avec pente relative .4 à chaque étape. En complément, on conserve un franchissement exploratoire où la distance normale positive dépasse 1 kHz_eq dans les 0,5 ms suivant un point à ±0,5 kHz_eq, sur une portion descendante dont la trajectoire automatique est moins pentue. Un trou réinitialise la recherche. L'intervalle accord–franchissement et le temps de projection sur la courbe automatique sont exportés. L'échantillonnage ≤0,02 ms borne l'intervalle numérique, tandis que la séparation mesurable peut être retardée de plusieurs trames par rapport à la bifurcation acoustique.

- **30/33** présentent une croissance dès la trajectoire DP. V2 en localise 18, dont une incertaine, et la règle exploratoire en propose 12 autres. Un événement à quatre pas se trouve à ±0,5 ms du franchissement sur l'axe automatique dans 19 cas.
- **164** présente la première croissance dans la courbe dense, **218** dans la courbe simplifiée avant fusion et **206** dans la courbe finale. Ces changements d'étape localisent l'apparition du signal dans le pipeline. Les opérations qui se succèdent entre deux étapes, dont le raffinement sous-bin et le traitement des extrémités, restent agrégées.
- Les quatre faux négatifs V2 ont un franchissement final exploratoire. **444**, **165** et **182** ont aussi un franchissement DP, respectivement à 352,296, 557,935 et 1040,655 ms sur l'axe manuel. **164** reste sans localisation DP et son franchissement dense est documenté dans le CSV.

## T02–T03 — Mesures et choix locaux

On reprend le profil normal de R03, le choix de l'alternative descendante selon le gain DP et l'étiquetage R03 par interpolation manuelle. L'étiquette exige une origine et un meilleur candidat à ≤3 kHz de la référence et une marge ≥0,5 kHz. Les annotations interviennent dans l'analyse hors ligne. La branche de production exploite les seules mesures acoustiques et les coûts DP.

P1–P3 comparent les médianes descente/choix DP pour l'Evidence, le contraste aux flancs et la largeur à mi-contraste. P4 mesure la différence entre la pente moyenne des quatre pas et la pente prédite à l'origine, en kHz/ms. P5–P7 divisent les médianes des deux chemins par la valeur mesurée à la seed. P8 est l'écart-type des quatre pentes, en kHz/ms. Les mesures indisponibles restent vides. Les distributions sont accompagnées de quartiles, de matrices de Spearman et de leurs effectifs par paire.

Sur les 82 négatifs, 322 événements comparables passent la condition géométrique initiale d'existence d'une alternative plus descendante. Dans les deux groupes humains, on observe 147 choix DP préférés (123 sur les négatifs), trois alternatives descendantes préférées (dont une sur les négatifs) et de nombreux cas ambigus ou en bord de référence. Les rapports médians P1 sont .099 contre .975, P2 .221 contre 1.035 et P3 1.062 contre 1.149 pour DP contre descente. P2 et P3 sont plus souvent indisponibles lorsque le DP est préféré.

Dans les classes de pente absolue antérieure [0,5[, [5,15[ et ≥15 kHz/ms, les effectifs descente sont de 1, 2 et 0. Le filtre P1 ≥.8 et ≤1.25 conserve les trois cas descente et accepte 23/147 cas DP. En ajoutant P2 ≥.9, avec au moins trois contrastes disponibles par chemin, les effectifs sont de 3/3 et 20/147. Il s'agit d'une grille descriptive sur les événements mesurés, avant les autres garde-fous de production. Les fenêtres adjacentes partagent des trames et l'ensemble provient d'un seul WAV. Les effectifs ne soutiennent pas des seuils distincts par pente. On reprend les seuils simples E80 et C90 de R05 et on évalue un gain de pente sur les quatre pas, sans ajuster les seuils sur la courbe manuelle.

## T04 — Variantes rejouées

`ridge_preference_config` est disponible sur le tracker et sur `process_reassigned_fast`. Une configuration exige quatre pas complets. B reprend le filtre Evidence de R05 et C ajoute le contraste. F ajoute à B un gain de descente moyenne de .5 bin/trame par rapport au choix DP, y compris lorsque le DP a choisi un point hors maximum. G ajoute le contraste à F. Le seuil en bins dépend de la résolution temps-fréquence. Le filtre conserve les garde-fous R05 d'Evidence absolue ≥.13, de rapport maximal 1.25 et de perte DP ≤5. Le tracker engage un pas puis réévalue. Il utilise la même comptabilité du score cumulé et le même arrêt au meilleur préfixe.

## T05 — Rejeu Nycto

| Configuration | Modifiés /115 | Corrigés /33 | Persistants | Perte de couverture positive | Alertes /82 | Normale moyenne | Normale après bifurcation (positifs) | Début / fin MAE (ms) | Couverture | Modélisation (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A baseline | 0 | 0 | 33 | 0 | 0 | .13056 | 2.467 | .343 / .224 | 92.24 % | 1.85 |
| B E80 | 27 | 1 | 30 | 2 | 1 | .13010 | 2.041 | .343 / .213 | 92.51 % | 3.37 |
| C E80 C90 | 20 | 1 | 32 | 0 | 2 | .12737 | 2.216 | .343 / .219 | 92.52 % | 3.27 |
| F E80 + gain de pente | 11 | 1 | 31 | 1 | 2 | .12401 | 2.059 | .343 / .209 | 92.51 % | 3.28 |
| G E80 C90 + gain de pente | 7 | 1 | 32 | 0 | 2 | .12402 | 2.214 | .343 / .214 | 92.51 % | 3.32 |

Distances en kHz_eq. La normale moyenne est la moyenne par chirp des normales couvertes. La fenêtre de queue débute au dernier accord de la baseline finale, avec repli sur son dernier quart de référence lorsque le franchissement manque. La colonne « après bifurcation » agrège les 33 positifs. La détection commune prend 5,02 s. Les temps de modélisation mesurent la chaîne série sans collecte des diagnostics. Chaque configuration a aussi fait l'objet d'un passage instrumenté qui produit exactement la même sortie finale.

Une correction exige disparition du signal V2, erreur de queue <1 kHz_eq et gain ≥.5 kHz_eq sur les normales de queue couvertes dans les deux courbes. La couverture globale et de queue peuvent perdre au plus deux points de pourcentage. Le candidat ne peut se terminer plus de 0,1 ms avant la plus précoce des fins manuelle et baseline. Une alerte négative indique une apparition V2, une hausse de l'erreur de queue appariée ≥.5 kHz_eq ou une perte de couverture ou de fin détectée par ce garde-fou. Ces seuils constituent des critères exploratoires de comptage.

- **203** est corrigé par B, C, F et G. L'erreur de queue passe de 5,925 à .484 ou .442 kHz_eq et la couverture de 26,8 % à 100 %.
- **98** perd de la couverture avec B et F. **172** en perd avec B. Ces cas sont exclus des corrections. Tous les autres positifs sont persistants et identifiés individuellement dans `cases.csv`.
- **432** déclenche une alerte de couverture ou de fin avec les quatre variantes, **186** avec F et G. **105** déclenche une nouvelle divergence V2 avec C et son erreur appariée de queue augmente de .550 kHz_eq. Ces alertes nécessitent une revue visuelle.

## D03/R05 — Développement

Rejeu sur les 78 WAV positifs scellés du développement, avec six processus, 795 références, 604 associations et 603 courbes par configuration. On utilise la métrique historique R05 sur la sortie du tracker, avant la chaîne de l'Analyseur. Les seuils ont été confrontés au développement et à Nycto. Les corpus indépendants de validation et de test sont réservés.

| Configuration | Modifiés | Dans la tolérance | MAE normale (kHz_eq) | MAE fin (ms) | Fins améliorées / dégradées >0,1 ms | Divergences strictes |
|---|---:|---:|---:|---:|---:|---:|
| A | 0 | 92.917 % | .80563 | .57811 | 0 / 0 | 3 |
| B | 103 | 92.924 % | .80486 | .53669 | 25 / 8 | 1 |
| C | 67 | 92.924 % | .80569 | .56617 | 9 / 5 | 3 |
| F | 87 | 92.930 % | .80432 | .53358 | 26 / 9 | 1 |
| G | 57 | 92.927 % | .80556 | .55691 | 12 / 5 | 3 |

Sur D03, B et F réduisent chacun deux signaux stricts, dont un seul franchit le garde-fou historique de couverture globale. F donne la plus faible erreur moyenne de fin. L'amélioration de précision reste faible et les fins individuelles peuvent se dégrader. Les résultats de Nycto et D03 ne justifient pas d'activer une configuration par défaut. La recherche de candidates repose sur des maxima distincts dès la prochaine colonne. Une branche peut devenir distincte plus tard ou avant la seed, hors du périmètre de ce mécanisme.

## T06 — Fichiers et reproduction

Depuis le dépôt, avec les dépendances historiques de R03–R05, Bat Acoustic Analyser et l'exporteur A02 du laboratoire (révision `af25a4e`) disponibles localement.

```text
python -m benchmark.four_step_nycto_replay --wav <WAV> --app <Analyseur> --configs benchmark/four_step_configs.json --output <replay>
python -m benchmark.four_step_nycto_analysis --data <calibration> --replay <replay> --wav <WAV> --output <nycto>
python -m benchmark.four_step_statistics <nycto>/features.csv <nycto>
python -m benchmark.ridge_branch_replay --manifest <development.csv> --snapshot <D03-1b> --configs benchmark/four_step_configs.json --output <d03> --workers 6
```

Depuis le checkout de l'exporteur, appeler `python -m laboratory.chirp_scores <nycto>/a02_input.json <nycto>/inspection`. Dans l'Analyseur, ouvrir `inspection/chirp_scores.csv` via « Comparer les résultats chirps enregistrés », en gardant `chirp_trajectories.json` à côté. Le lecteur de l'Analyseur valide les empreintes, les unités et les identités des 575 lignes (115 références × 5 configurations). Le répertoire local `results/nycto` contient aussi les profils de décision sous forme de mesures P1–P8, les distributions, les matrices de corrélation et la liste des cas par configuration.

La suite de tests de la branche donne 129 succès. Deux échecs se reproduisent sur le commit de départ `f05dafd` dans le même environnement, sur le réassignement du ton pur et la conservation de la grille de temps lors du raffinement sous-bin.
