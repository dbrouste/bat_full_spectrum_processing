# Nettoyage automatique de fin de H2

Le suivi groupé `track_and_group_candidates` coupe par défaut les fins de H2
confirmées avant de regrouper les fragments. Bat Acoustic Analyser utilise
la même fonction `clean_h2_tracks` sur les nouveaux tracés automatiques d'un WAV.
Le traitement compare les trajectoires denses d'origine puis raccourcit
uniquement les H2 retenues. Les suivis individuels ne disposent pas du contexte
des autres candidats. Pour comparer avec l'ancien comportement, passer
`cleanup_h2=False` au suivi groupé.

Ne pas inclure d'annotations manuelles dans les candidats. Une descente
prématurée de H1 peut faire apparaître une divergence sur une H2 correcte.
Si le suivi de H1 s'arrête trop tôt, la limite obligatoire peut également
raccourcir une H2 encore visible. Pour vérifier ce cas, comparer
`parent_end_ms`, `original_end_ms` et `proposed_end_ms` sur le spectrogramme.

## Diagnostic en lecture seule

La commande `benchmark.harmonic_cleanup` permet d'inspecter les décisions
sans modifier les données. L'opérateur sélectionne une H2 présumée. Les autres
trajectoires fournies constituent les parents possibles.

Depuis la racine du dépôt, exécuter par exemple

```powershell
python -m benchmark.harmonic_cleanup tracks.json --h2 127 --output diagnostic.json
```

Le JSON d'entrée associe chaque identifiant à une liste de points denses.
Chaque point contient, dans l'ordre, le temps absolu en ms, la fréquence
en kHz, la valeur de `ridge_evidence` et le SNR local en dB. Le SNR doit
correspondre aux mêmes positions temps-fréquence que les points conservés.
Les annotations simplifiées seules ne suffisent pas. Le fichier de sortie
doit être nouveau.

## Interprétation

Le diagnostic compare d'abord les premières 0,35 ms communes à chaque
parent possible (`match_method = initial`).
Il demande un support acoustique et un écart absolu entre H2/2 et H1
d'au plus 3 kHz sur au moins 80 % des points. La pente de cet écart signé
sur les points en accord doit rester entre −8 et +8 kHz/ms.

Si le début de H2 ne permet pas cette association et que H2 dépasse la fin
du parent de plus de 0,40 ms, le moteur recherche un accord plus tardif
(`match_method = delayed`). Il exige au moins 0,70 ms d'accord continu
(deux fois `lock_ms`), commençant dans les 0,70 premières ms de H2
et se terminant à 0,20 ms ou moins de la fin de H1. Les deux tracés doivent
respecter les seuils de support acoustique à chaque point. Les limites
d'écart de fréquence et de pente restent les mêmes. Un intervalle de plus
de 0,12 ms entre deux points interrompt l'accord.
Si plusieurs parents conviennent, même par des méthodes différentes, le
tracé reste intact.

Une fois H1 identifiée sans ambiguïté, **H2 ne peut pas dépasser la fin de
H1 de plus de 0,40 ms** (`max_overrun_ms`). Même si le signal reste fort,
le moteur conserve au plus le dernier point mesuré à la limite ou avant
celle-ci. Il n'ajoute aucun point et ne prolonge jamais une H2 plus courte.

Une coupure plus précoce reste possible en cas de divergence persistante ou de
perte de support près de la fin de H1 avec dépassement supérieur à 0,20 ms.
Le signal est considéré comme faible si l'évidence est inférieure à 0,25 ou
le SNR inférieur à 10 dB. La rupture doit durer au moins 0,12 ms entre
la première et la dernière observation faible ou divergente. Une reprise
cohérente avec H1 invalide la rupture. Au-delà de H1, l'erreur harmonique
vaut `null`, sans extrapolation.

- `propose_trim` conserve le dernier point avant la rupture ou applique la
  limite temporelle (`max_overrun`). L'indice de fin est inclus dans
  `proposed_points`. Les indices commencent à zéro.
- `review` signale un dépassement de plus de 0,20 ms et au plus 0,40 ms
  sans rupture confirmée.
- `keep` conserve le tracé, y compris pour une association absente ou ambiguë.

Les seuils de `CleanupConfig` sont exploratoires. Le module ne traite pas H3
et ne corrige jamais la fin du parent.
