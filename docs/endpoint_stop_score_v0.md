# Score local de fin de chirp — fiche de cadrage V0

Date : 8 décembre 2026.
Statut : score expérimental implémenté et profil de la revue enregistré.

Le profil `V0_REVIEW_CONFIG` dans `bat_analysis.endpoint_stop_score` reproduit
les paramètres de la revue à 6 kHz par trame. Passer ce profil via
`endpoint_score_config` et fournir un dictionnaire `diagnostics` à
`track_reassigned_ridge`. Avec `experimental_endpoints=True`, le suivi utilise
par défaut le plafond de 6 kHz. La revue utilise un SNR de 12 dB à gauche
et une Evidence relative de 50 % à droite pour D04.

L'entrée `endpoint_stop_score_v0` contient les indicateurs de la crête dense,
les contributions, le score, la fin proposée et la fin D04. La proposition
V0 sert à la revue. D04 détermine la trajectoire retournée.

## Objectif et périmètre validés

Estimer la fin droite d'un chirp par un score combinant plusieurs indices locaux, plutôt que par une condition isolée. Première version exclusivement en diagnostic : aucune modification des annotations automatiques, de la coupe effective ou des réglages de production.

La cohérence avec les autres chirps est explicitement exclue de V0, y compris tout délai de fin estimé à partir des voisins. Elle pourra constituer une extension ultérieure.

## Signaux candidats

- Evidence relative au maximum de la trajectoire du même chirp ou de la même harmonique.
- Evidence absolue, avec unités et échelle documentées ; ne pas l'assimiler à un SNR physique.
- SNR local selon la définition existante de l'algorithme.
- Variation persistante de l'Evidence le long de la trajectoire, normalisée par rapport à son maximum, et interaction avec la pente fréquentielle locale. La fenêtre, la normalisation et la forme de cette interaction restent à déterminer.

Une pente faible ne suffit pas à conclure à une fin : préserver les portions quasi horizontales valides. Éviter le double comptage des indicateurs corrélés, notamment les différentes expressions de l'Evidence.

## Première formulation expérimentale

Transformer les indicateurs en contributions comprises entre 0 et 1, orientées dans le sens « indice d'arrêt ». Combiner les contributions par une moyenne pondérée à poids positifs, de somme 1. Le score est un indice expérimental, pas une probabilité calibrée.

La fin proposée correspond au premier dépassement persistant d'un seuil dans la zone de recherche après la seed. Exprimer la persistance en durée, pour ne pas la rendre dépendante du nombre de points. Déterminer expérimentalement la zone admissible, les fenêtres, les transformations, les poids, le seuil et la durée de persistance. Aucun nombre arbitraire n'est validé à ce stade.

Conserver la trajectoire dense avant coupe : une fin déjà tronquée ne permet pas d'évaluer un arrêt plus tardif. Identifier explicitement les cas où la trajectoire disponible est insuffisante. Le score V0 n'a pas vocation à réparer le suivi lui-même.

## Diagnostic et exports

Afficher le spectrogramme d'Evidence avec la trajectoire avant coupe, la fin actuelle, la fin proposée et l'annotation manuelle lorsqu'elle existe.

Afficher des courbes synchronisées : score total, seuil et contributions individuelles masquables, en complément du SNR, de l'Evidence relative et de la pente. Rendre les poids, le seuil et la persistance expérimentaux explicites.

Exporter par point les temps, fréquences, indicateurs et contributions ; par chirp les identifiants WAV/chirp, le statut harmonique, les fins actuelle/proposée/manuelle, les paramètres, les motifs d'indisponibilité et les erreurs. Enregistrer versions du code, configuration et empreintes des données.

## Calculs et optimisation

Séparer le traitement coûteux du balayage des paramètres :

1. Calculer et mettre en cache la trajectoire dense et les indicateurs locaux nécessaires.
2. Rejouer le score et la décision sur ces données sans recalculer le traitement audio.
3. Effectuer une recherche grossière puis affinée des poids et du seuil ; inclure les fenêtres et la persistance si nécessaire.
4. Prévoir traitements par lots, reprise après interruption et journal des configurations évaluées.

Invalider le cache si les données, le suivi ou l'extraction des indicateurs changent. Si les fenêtres sont optimisées, conserver des signaux bruts suffisants pour les recalculer à faible coût. Le cache n'est réutilisable à l'identique que tant que le suivi reste indépendant du score.

Les annotations manuelles servent à l'analyse, au réglage sur le développement et à l'évaluation ; elles ne sont jamais une entrée du calcul automatique du score.

## Évaluation scientifique

Comparer à la règle de fin actuelle sur les mêmes trajectoires et les mêmes chirps appariés. Mesurer l'erreur géométrique de fin selon la convention du projet, l'erreur temporelle signée et absolue, les quantiles et les cas extrêmes, les prolongements évités, les nouvelles troncatures et la couverture.

Optimiser l'erreur de fin avec une pénalisation explicite des coupes trop précoces ; fixer cette pénalisation avant la sélection finale. Examiner les résultats par session, qualité du signal, pente finale et statut harmonique. Ne pas confondre annotations sélectives et absence de chirps non annotés.

Séparer les sessions de réglage et de validation ; ne pas réajuster sur la validation. Respecter les partitions existantes, notamment le test historique réservé du 14 juillet 2026. Comparer les variantes avec et sans chaque famille d'indicateurs pour vérifier leur apport réel.

## Étapes de réalisation

- [ ] SF-V0-01 — inventorier le suivi dense avant coupe, les indicateurs disponibles et les interfaces de diagnostic.
- [ ] SF-V0-02 — extraire et versionner les indicateurs dans un cache rejouable.
- [x] SF-V0-03 — implémenter le score expérimental et la fin proposée, sans coupe effective.
- [ ] SF-V0-04 — intégrer courbes, repères et exports au diagnostic.
- [ ] SF-V0-05 — implémenter la recherche de paramètres reproductible et reprenable.
- [ ] SF-V0-06 — benchmark, analyse des troncatures et revue visuelle.
- [ ] SF-V0-07 — décider de la suite à partir des résultats ; aucune activation en production implicite.

Extension ultérieure distincte : cohérence entre chirps similaires, avec confiance des voisins et exclusion du chirp évalué de sa propre référence.
