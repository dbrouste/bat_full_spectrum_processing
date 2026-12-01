# Traitement des échos — spécification de recherche

## Objectifs

Réduire les faux chirps causés par les réflexions, empêcher le suivi de basculer sur un écho et mieux estimer les extrémités et la durée réelle des émissions, sans dégrader le rappel des vrais chirps. Conserver le spectrogramme et les mesures acoustiques originaux intacts.

## État actuel

- Le NMS du détecteur élimine les candidats proches en temps/fréquence ; il ne réalise pas une soustraction physique de l'écho.
- `trim_rebound_echo_tail`, activé par `trim_echo_rebound`, intervient après le suivi et l'Endpoint Refinement (voir `bat_analysis/reassignment_tracking.py` et `bat_analysis/ridge_confidence.py`). Il tronque la fin d'une FM descendante en cas de remontée brusque (> 4,5 kHz) et persistante (médiane des cinq points suivants >= 4 kHz), après une descente >= 15 kHz et dans la partie tardive de la trajectoire. Il ne modifie pas le spectrogramme. Il peut manquer les raccords progressifs ou tronquer des remontées authentiques.

## Benchmark A/B de la suppression d'écho en fin de trajectoire

- [ ] Évaluer l'utilité réelle de `trim_echo_rebound` (`trim_rebound_echo_tail`) après le suivi fréquentiel et l'Endpoint Refinement. Ne pas confondre ce module avec le NMS de détection des candidats.
- [ ] Utiliser l'intégralité du corpus annoté disponible, conserver les partitions existantes et réserver le test final à la confirmation après décision sur la calibration/validation.
- [ ] Comparer deux exécutions du même commit avec les mêmes WAV, annotations, paramètres de détection/suivi, graines et appariements de référence : A = module activé (défaut), B = module désactivé (`--no-echo-trim` dans `benchmark.reassignment_detector_seeds`). Ne modifier aucun autre paramètre. Vérifier que l'option est propagée dans le pipeline réellement utilisé par Bat-Acoustic-Analyser ; adapter les autres scripts de benchmark si nécessaire.
- [ ] Comparer les trajectoires denses avant simplification, y compris les extrémités, et isoler uniquement les chirps dont la trajectoire change (tolérance numérique explicite). Conserver les identifiants stables WAV/session/chirp et signaler séparément les changements d'appariement ou les échecs.
- [ ] Calculer par chirp le delta du score géométrique de référence (métrique square-normal partagée avec Bat-Chirp-Laboratory), les erreurs fréquentielles et temporelles, notamment l'erreur signée et absolue de fin, le nombre de points retirés et la durée retirée. Enregistrer aussi le SNR et les diagnostics `echo_tail_confidence`. Classer améliorations, dégradations et cas neutres selon une convention de signe documentée.
- [ ] Produire un rapport global (nombre total, nombre et proportion de chirps modifiés, gains/pertes, distributions des deltas) et un CSV/JSON de revue des seuls cas modifiés, triés par impact géométrique. Réutiliser `benchmark.compare_reports` si compatible, sans se limiter à une comparaison des scores arrondis.
- [ ] Intégrer ces cas dans l'interface de revue scientifique de Bat-Acoustic-Analyser : spectrogramme commun, trois trajectoires superposées (annotation manuelle, A activé, B désactivé), zoom sur la fin, navigation et décision humaine (A préférable / B préférable / équivalent / incertain), avec commentaire et sauvegarde des décisions.
- [ ] Sur les cas modifiés, distinguer vraie correction d'écho, troncature d'un vrai chirp et autres erreurs (bruit, harmonique, changement de crête). Décider sur les résultats si le module doit être conservé, ajusté ou désactivé ; ne pas modifier son comportement par défaut avant le benchmark et la revue.

**Livrables attendus :** deux rapports reproductibles avec paramètres/commit, rapport comparatif et cohorte de revue ciblée, décisions humaines, recommandation argumentée.

## Nouveau module préventif : estimation locale des échos

Hypothèse expérimentale : une réflexion reproduit tout ou partie d'une structure antérieure avec un retard, une atténuation fréquentielle et éventuellement une déformation. Le module doit fonctionner sans trajectoire initiale ni annotation manuelle. Une ressemblance retardée seule ne suffit pas à distinguer écho et émission indépendante.

### Étapes proposées

1. Calculer le spectrogramme Reassignment Flattop et la carte Evidence de référence. Déterminer explicitement les représentations utilisées par le détecteur et le suivi ; placer la correction avant les étapes qu'elle doit influencer.
2. Estimer, par corrélation locale normalisée de motifs temps-fréquence, les retards candidats (0,2 à 10 ms comme plage initiale à calibrer), la similarité, la cohérence du retard sur plusieurs cellules et l'atténuation. Ne pas favoriser les zones silencieuses ou la simple autocorrélation d'une crête continue ; exiger un support énergétique et rechercher des motifs partiels. Envisager plusieurs retards pour les réflexions multiples.
3. Combiner ces indices en une carte de vraisemblance d'écho `P_echo(t,f)` bornée entre 0 et 1. Ne l'appeler probabilité calibrée qu'après validation. Conserver les zones ambiguës.
4. Commencer en mode diagnostic seulement. Après validation visuelle, tester l'atténuation progressive `E_corr(t,f) = E(t,f) * (1 - lambda * P_echo(t,f))`, pour une Evidence non négative sur une échelle adaptée (sinon convertir avant application). `lambda` est réglable de 0 à 1 ; 0 reproduit la référence. Ne pas effacer ni modifier les WAV, le spectrogramme de référence ou les données utilisées pour les mesures physiques. Éviter d'atténuer le signal direct lors des superpositions.

### Fréquence et retard

L'absorption atmosphérique augmente généralement avec la fréquence ultrasonore ; une réflexion peut donc rester détectable surtout aux fréquences basses. Un écho retardé de tau a parcouru un excès de trajet d'environ `c * tau` (c = vitesse du son). Un modèle initial en dB peut combiner un coefficient de réflexion/géométrie inconnu et une perte atmosphérique dépendant de la fréquence, de l'excès de trajet et des conditions atmosphériques. Ne pas assimiler la détectabilité accrue des basses fréquences à une probabilité intrinsèque de réflexion plus élevée. Rechercher notamment les échos partiels sans hautes fréquences ; ne jamais pénaliser une basse fréquence sur ce seul critère. Exiger une structure antérieure compatible et conserver des paramètres ajustables.

### Chirps horizontaux et faiblement modulés

Un chirp quasi horizontal peut se superposer à sa réflexion à la même fréquence ; l'écho peut allonger sa durée apparente. La similarité géométrique devient alors peu discriminante. Estimer la pente locale à partir de la représentation temps-fréquence, sans nécessiter la trajectoire finale, et pondérer progressivement les indices :

- FM pentue : similarité géométrique décalée et cohérence de retard.
- FM peu pentue : combinaison géométrie / variations d'enveloppe énergétique.
- Quasi horizontal : enveloppe temporelle de puissance, répétitions retardées, décroissance et éventuels changements de régime ; la seule décroissance ne prouve pas un écho.

En cas d'ambiguïté (émission horizontale réellement longue, superposition directe/écho, buzz ou chirps indépendants rapprochés), limiter ou désactiver la correction. Le signal mono ne permet pas toujours d'identifier séparément les contributions directes et réfléchies.

### Visualisations de diagnostic

- [ ] `Echo Delay Map` : retard candidat retenu, avec masque de validité.
- [ ] `Echo Similarity Map` : score de ressemblance locale.
- [ ] `Echo Probability` : vraisemblance d'écho (non calibrée initialement).
- [ ] `Echo Suppressed Evidence` : carte corrigée.
- [ ] `Echo Removed Evidence` : différence entre Evidence originale et corrigée.

Rendre les vues accessibles dans la fenêtre de diagnostic, alignées sur le spectrogramme et les graphes synchronisés, et conserver les paramètres de chaque expérience. Permettre l'activation/désactivation sans écraser les annotations manuelles.

## Benchmark factoriel du traitement des échos

| Configuration | Préventif | Trimming final |
| --- | --- | --- |
| A — référence | Non | Non |
| B — actuel | Non | Oui |
| C — préventif seul | Oui | Non |
| D — combiné | Oui | Oui |

Garder le NMS et tous les autres paramètres constants. Comparer rappel, faux positifs sur négatifs fiables, score géométrique partagé, erreurs fréquentielles et temporelles début/fin, durée, couverture et temps de calcul. Revue ciblée des trajectoires modifiées (spectrogramme et annotation manuelle communs) et des détections gagnées/perdues. Stratifier par SNR, fréquence, pente (inclure explicitement les chirps horizontaux), échos partiels/multiples, superpositions et émissions rapprochées. Respecter les partitions et ne pas optimiser sur le test réservé.

Pour vérifier la carte indépendamment du détecteur, constituer des cas réels revus et des exemples synthétiques contrôlés (ajout de copies retardées et filtrées à des chirps propres, avec différents retards, atténuations et recouvrements). Les synthèses complètent mais ne remplacent pas la validation réelle.

## Feuille de route

- [ ] Réaliser le benchmark A/B du trimming existant décrit ci-dessus.
- [ ] Prototyper la corrélation locale, les retards et les indices de similarité sur des exemples contrôlés.
- [ ] Introduire la dépendance fréquence/retard et la pondération adaptative selon la pente et l'enveloppe.
- [ ] Afficher les cartes en mode diagnostic sans modifier la détection ; examiner les faux masquages et cas ambigus.
- [ ] Intégrer une atténuation progressive optionnelle dans Evidence, désactivée par défaut.
- [ ] Lancer le benchmark factoriel A/B/C/D et la revue humaine ciblée ; décider de la configuration finale sur résultats.

**Statut :** spécification de travail. Les paramètres de recherche proposés ne sont pas validés. Aucun nouveau module implémenté ni benchmark lancé.
