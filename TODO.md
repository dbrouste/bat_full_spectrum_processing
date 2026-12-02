# TODO — Bat Full Spectrum Processing

- [ ] [Traitement des échos](docs/echo_processing.md) — benchmark A/B du module actuel, développement d'une suppression préventive adaptée à la fréquence, au retard et à la pente (dont les chirps horizontaux), diagnostics et validation scientifique.

- [ ] **Simplification des courbes pondérée par Evidence** — maximiser la précision fréquentielle au voisinage du maximum d'Evidence du chirp, identifié sur la trajectoire dense avant simplification. Préserver explicitement ce point et privilégier une tolérance géométrique plus stricte autour de celui-ci, sans dégrader excessivement le reste de la courbe. Utiliser les valeurs d'Evidence, et non la puissance acoustique, pour pondérer la simplification. Vérifier par benchmark l'erreur fréquentielle au maximum d'Evidence et la géométrie globale, à budget de points comparable.
