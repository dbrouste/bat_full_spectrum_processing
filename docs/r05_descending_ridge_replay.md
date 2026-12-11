# R05 - First full-trajectory preference screen

Run on frozen D03 development positive WAVs only (78 WAVs, 795 manual chirps,
604 matched, 603 tracked in every configuration). 11 configurations including
the baseline, 6644 chirp/configuration rows. Runtime about 72 s with six workers
on NucBox_K8. No holdout, validation or negative WAVs accessed. Code revision
e734495; outputs local in Python-data/r05-descending-ridge-20261212-v1
(protocol.json, per_wav.jsonl, chirps.csv, summary.json, summary_paired.json).

## Rule

Opt-in ridge_preference_config; None is the unchanged default. Four-frame
lookahead, only when the existing DP selected continuation and a distinct
descending local maximum exists. Choose the descending candidate with the
highest original DP gain; permit the switch only if its median Evidence is
within [e_min,1.25] times continuation, absolute Evidence >=.13 and DP loss <=5.
Optional gates: contrast ratio >=c_min, inverse width ratio <=w_max
(i.e. wider descents allowed), and seed-relative descent contrast >=seed_c_min
plus descent width/seed width in [.5,3]. Contrast/width gates require at least
three measured frames on both paths; seed is a single normal profile at anchor
using the prior slope (zero if unavailable). Missing required measures abstain.
Only the first step is committed; re-evaluate next frame. The raw DP
reward and cumulative stopping rule are unchanged, as are all downstream
refinement stages. These thresholds and the candidate width direction are
experimental, not learned optimums.

## Paired full trajectory results

Score = within SNR-adjusted tolerance fraction from square_normals_v1 (50
manual normals; uncovered normals count as failures). Mean over matched
references; same 604 references for every config, including one tracking
failure. Endpoint errors are absolute temporal errors for tracked curves.

| Config | Changed curves | Within tolerance % | Mean geometric error kHz_eq | Mean end error ms | End improved / degraded >0.1 ms |
|---|---:|---:|---:|---:|---:|
| A baseline | 0 | 92.917 | .80563 | .57811 | 0 / 0 |
| B E80 | 103 | 92.924 | .80486 | .53669 | 25 / 8 |
| B E90 | 86 | 92.927 | .80526 | .55642 | 17 / 7 |
| C E80 C80 | 79 | 92.921 | .80571 | .56250 | 11 / 5 |
| C E80 C90 | 67 | 92.924 | .80569 | .56617 | 9 / 5 |
| C E85 C95 | 61 | 92.921 | .80591 | .56617 | 9 / 5 |
| C E90 C100 | 41 | 92.921 | .80604 | .57170 | 5 / 4 |
| D E80 C80 W100 | 45 | 92.924 | .80540 | .57110 | 4 / 4 |
| D E85 C90 W110 | 47 | 92.917 | .80583 | .57062 | 4 / 3 |
| E E80 C80 seed30 | 58 | 92.921 | .80569 | .56290 | 8 / 2 |
| E E80 C80 seed60 | 36 | 92.917 | .80593 | .56965 | 3 / 0 |

No meaningful improvement in overall tracking precision (best difference
+0.010 percentage points). B E80 reduced average end error 0.0414 ms
(7.2%), group-average reduction 0.0280 ms; 25 improved and 8 degraded by
more than 0.1 ms; largest degradation +1.604 ms. Several largest gains are
from the same 2025-06-15 session. B E90 has smaller endpoint benefit but fewer
changed curves. The contrast and width gates do not add a clear final-curve
benefit in this initial grid, despite R04 local discrimination. Seed gates
mainly reduce interventions. Do not interpret as proof that contrast/width
have no useful role; thresholds, measurement, candidate definition and
one-step switching may be limiting. No config is selected for production.

## Next iteration

Inspect changed curves and post-end events. Distinguish true in-chirp
branch corrections from changes in tail/endpoint trimming, inspect why a
locally good alternative fails to alter final trajectory, and consider
persistent descent support rather than committing a single new point.
Evaluate slope-specific rules only when supported by adequate independent
cases. Use fixed matched set, include negative WAVs for FP analysis if
changing detection/acceptance, and reserve independent validation for a
frozen candidate. Seven targeted unit tests passed. This new R05 branch
does not yet have a reviewed hash in the desktop diagnostic allowlist;
R01-R04 diagnostic branch remains available without changes.
