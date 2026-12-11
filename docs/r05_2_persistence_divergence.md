# R05.2 - Persistence and reference-normal divergence

Frozen development positives only: 78 WAVs, 795 manual references, 604 matched,
603 tracked. No validation/test access. Replay revision 1a74875; 10 variants
including baseline. Default tracking unchanged.

## Persistence

On a permitted override, commit the original DP alternative's first 1, 2,
or 4 transitions, retaining the original cumulative reward and slope costs.
Re-evaluate after the commitment. A retained path can still end inside the
committed block because the original best-prefix criterion is unchanged.

| Configuration | Within tolerance % | End MAE ms | Changed curves |
|---|---:|---:|---:|
| Baseline | 92.917 | .57811 | 0 |
| E80 M1 | 92.924 | .53669 | 103 |
| E80 M2 | 92.924 | .53681 | 103 |
| E80 M4 | 92.911 | .54008 | 103 |
| E80 C90 M1 | 92.924 | .56617 | 67 |
| E80 C90 M2 | 92.924 | .56617 | 67 |
| E80 C90 M4 | 92.924 | .56581 | 67 |
| E80 C80 W100 M1 | 92.924 | .57110 | 45 |
| E80 C80 W100 M2 | 92.924 | .57110 | 45 |
| E80 C80 W100 M4 | 92.924 | .57074 | 45 |

No meaningful advantage to 2 or 4 committed points. Retain M1 as the
experimental comparison baseline, not as a new production default.

## Locating divergence

Use 61 normal samples on the canonical square_normals_v1 manual polyline,
not vertical error, no extrapolation. The shared geometry defines normals
toward positive frequency and uses manual-derived time calibration.
At a manual time, measure signed normal distance to the matched automatic
polyline. Positive growing separation is expected when the reference descends
but the auto curve remains flat. Measure slopes around reference and matched
auto times on each curve's own axis (half window 0.05-0.15 ms).

Strict screen: crossing from absolute normal error <=1 to positive error >1
kHz_eq, contiguous run of at least three samples reaching final third,
with at least three successive samples where manual slope <=-3 kHz/ms,
auto magnitude <=2 kHz/ms and <=50% of manual magnitude; last run error
>=1.5 and growth >=1 kHz_eq. Report last agreement, first crossing,
confirmation and auto intersection time separately. The first crossing
is an operational localization, not an exact physical branching time.
Missing intersections stay missing; a gap cannot be used as evidence of
agreement. Broad sensitivity screen: near=.5, terminal=1, growth=.5,
manual descent >=1, auto magnitude <=3 and <=60% of manual magnitude.
All criteria provisional; both screens require visual review.

| Result | Strict | Broad |
|---|---:|---:|
| Baseline flagged chirps | 3 | 6 |
| Distinct WAVs | 2 | 4 |
| R03 event within +/-0.5 ms of auto divergence | 2 | 3 |
| E80 M1/M2/M4 flagged chirps | 1 | 5 |
| E80 reduction in mean absolute error on common normals after baseline onset | 1.7705 | .6640 |
| Baseline mean tail coverage % | 83.33 | 85.36 |
| E80 mean tail coverage % | 72.22 | 80.60 |

The two contrast/width gates tested leave all flagged baseline cases
unchanged. In strict E80, one flag disappears with global coverage
preserved within 2 percentage points, another disappears with coverage
loss. Do not count the second as a clean correction. Common-normal errors
and tail coverage must be evaluated together.

Broad example: 20250615_175727.wav, chirp 5, crossing at 789.507 ms,
last agreement 789.463 ms, nearest R03 event 0.068 ms later on auto axis.
Tail normal MAE 4.887 -> .903 kHz_eq with identical tail coverage (57.1%).
Chirp 29 in the same WAV has reduced MAE but loses tail coverage.

Only six broad flags: insufficient to calibrate a general rule; strict
screens miss real cases without prior normal intersections or sustained
coverage. The existing R03 candidate detector also misses some divergence
windows; it requires distinct reachable maxima in the next single column.
Study a wider multi-frame branch search around the divergence and separate
missing candidate generation, decision error, and downstream truncation.
Do not infer that an absent R03 event proves an absent acoustic ridge.

Outputs local: Python-data/r05-persistence-divergence-20261212-v2/
per_wav.jsonl contains baseline and changed curves and normal profiles;
divergence_cases.csv, divergence_cases_broad.csv and corresponding
self-contained HTML reviews show trajectories and signed errors with
the localization interval. No WAV/annotation data committed.
Reproduce review:
    python -m benchmark.ridge_divergence_review --r05 <replay-dir> --r03 <R03-dir> [--broad]
