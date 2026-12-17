# Diagnostic de fin de H2

Le module `bat_analysis.harmonic_cleanup` travaille sur des trajectoires
automatiques d'un seul WAV avant simplification. Il ne modifie ni le suivi
ni les annotations. L'opérateur sélectionne une H2 présumée. Les autres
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

Le diagnostic recherche un parent unique sur les premières 0,35 ms communes.
Il demande un support acoustique et un écart absolu entre H2/2 et H1
d'au plus 3 kHz sur au moins 80 % des points. La pente de cet écart signé
sur les points en accord doit rester entre −8 et +8 kHz/ms.

Une coupure peut être proposée en cas de divergence persistante, ou de
perte de support près de la fin de H1 avec dépassement supérieur à 0,20 ms.
Le signal est considéré comme faible si l'évidence est inférieure à 0,25 ou
le SNR inférieur à 10 dB. La rupture doit durer au moins 0,12 ms entre
la première et la dernière observation faible ou divergente. Une reprise
cohérente avec H1 invalide la rupture. Au-delà de H1, l'erreur harmonique
vaut `null`, sans extrapolation.

- `propose_trim` conserve le dernier point avant la rupture, inclus dans
  `proposed_points`. Les indices commencent à zéro.
- `review` signale un dépassement sans rupture confirmée.
- `keep` conserve le tracé, y compris pour une association absente ou ambiguë.

Les seuils de `CleanupConfig` sont exploratoires. Le module ne traite pas H3
et ne corrige jamais la fin du parent.
