# Divergence localization v2 - Nycto calibration file

Reference-only experimental screen. No production tracker changes.
The legacy method remains the default for reproducibility.

- File: 20261024_183313.wav; 141 validated manual chirps, 115 matched per pipeline.
- Reference snapshot SHA256: 8f29b758c4b03e39963a69630fad0f146dfcb7de5ef4707d0b7c4b0d918550db.
- Recomputed normal profiles from the frozen replay of processing commit 11bda0a, including final app merging and simplification (12 points, tolerance 4 kHz, peak error .3 kHz).
- Raw and final app tracks were paired independently; results are not necessarily the same candidate.
- Adaptive reference sample spacing <= .02 ms. This is numerical sampling, not physical localization precision.
- Peak >=2 kHz_eq, growth >=2 kHz_eq, average growth rate >=2 kHz_eq/ms, last observed agreement within .5 kHz_eq, manual slope <=-1 kHz/ms and absolute auto slope <=.65 of manual slope. No minimum divergence duration. Missing intersections are not interpolated; flags with missing normals are uncertain.
- Raw tracker: 0 strict / 1 broad / 29 v2 (1 uncertain).
- Final app replay: 5 strict / 7 broad / 35 v2 (1 uncertain). One previous broad case (186) excluded by new thresholds. 29 new candidates relative to broad.
- User visually confirmed chirps 200 and 202. Both detected in final app replay: onset brackets 1822.1566--1822.1766 ms and 1838.3334--1838.3533 ms; peaks 6.65 and 6.21 kHz_eq.
- Raw tracker 200 terminates before its reference tail, so it is not classified as a divergence. Raw tracker 202 detected (7.16 kHz_eq).
- Candidate counts do not measure precision or recall. Only the two user examples are confirmed here. This file is calibration data, not an independent test.

Local output: Python-data/nycto-divergence-20261024_183313/v2/ (ranking_v2.csv, comparison_v2.json, review_v2.html, reanalyze.py).
