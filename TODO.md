# TODO — Bat Full Spectrum Processing

- [ ] [Traitement des échos](docs/echo_processing.md) — benchmark A/B du module actuel, développement d'une suppression préventive adaptée à la fréquence, au retard et à la pente (dont les chirps horizontaux), diagnostics et validation scientifique.

- [ ] **Simplification des courbes pondérée par la puissance** — maximiser la précision fréquentielle au voisinage du maximum de puissance du chirp, identifié sur la trajectoire dense avant simplification. Préserver explicitement le point de puissance maximale et privilégier une tolérance géométrique plus stricte autour de celui-ci, sans dégrader excessivement le reste de la courbe. Vérifier par benchmark l'erreur sur la fréquence au maximum de puissance et sur la géométrie globale, à budget de points comparable. Utiliser la puissance acoustique originale, non l'Evidence corrigée.
