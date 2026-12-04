# A03 — Propositions harmoniques pour les annotations

Depuis ce dépôt, avec les dépendances de `requirements.txt` :

```powershell
python -m benchmark.annotation_harmonics annotations.json "C:/chemin/vers/les/wavs" harmonics-a03.json
```

L'entrée utilise le JSON d'annotations existant (section `files`, chirps
manuels validés, points `t_ms` et `f_khz`). Les WAV sont résolus sous la
racine indiquée. Le JSON de sortie doit être un nouveau fichier. Il contient
une ligne logique par annotation et les identités WAV/chirp nécessaires à une
intégration ultérieure. L'empreinte des annotations identifie la révision lue.

Le programme réutilise la carte Evidence tuned de D03. Pour chaque trajectoire,
il recherche les crêtes autour de 2f et 3f sur les mêmes trames. Par défaut,
la tolérance est de 2,5 kHz, le SNR minimal de 10 dB et l'Evidence minimale de
0,25 sur au moins quatre trames consécutives couvrant au moins 0,25 ms.
Le support peut couvrir une partie du chirp. Les propositions sans annotation
associée apparaissent dans `proposals` avec une liste d'identifiants vide.

Un rang renseigné est une proposition à revoir. Les liens concurrents et les
rapports isolés de 3:2 laissent le rang inconnu. Un écho décalé hors du couloir
fréquentiel est rejeté. Un écho ou un autre chirp dont la trajectoire reste
dans ce couloir peut encore produire une proposition. Les seuils sont
exploratoires et devront être vérifiés en D03.2 sur le corpus réel.

## Enrichissement des annotations existantes

Afficher le bilan avant écriture, puis demander une copie enrichie :

```powershell
python -m benchmark.apply_annotation_harmonics annotations.json harmonics-a03.json
python -m benchmark.apply_annotation_harmonics annotations.json harmonics-a03.json --output annotations-enrichies.json
```

Le rapport doit correspondre à l'empreinte du JSON source. Les résultats
sont ajoutés sous `harmonic` avec le statut `proposed`. Une décision
déjà enregistrée est conservée. La commande conserve le fichier d'origine
et refuse d'écraser une sortie existante.
