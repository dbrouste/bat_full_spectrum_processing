# R04 - Discriminatory power of ridge measurements

Completed 2026-12-12 on the R03 frozen development data, no additional WAVs
or held-out annotations read. Script: benchmark/ridge_branch_discrimination.py.
Local full results: Python-data/r04-descending-ridge-20261212-v2/analysis.json
and pairs.csv. The script needs scikit-learn (tested 1.7.2).

## Protocol

Compare continuation P to highest original-DP-scoring descending candidate D.
Use the R03 manual labels: 31 D wins and 373 P wins; six other wins excluded.
Hard cases: 0.8 <= E_D/E_P <= 1.25. All 31 D wins meet that criterion.
Candidate selection and slope predictor are based on tracker measurements,
never on the manual reference. The reference supplies only the labels.
Use log ratios E_D/E_P, C_D/C_P, W_P/W_D, and optionally absolute P contrast
and magnitude of the previous predicted slope. Fixed L2 logistic C=1,
training-only scaling, class-balanced training weights; leave one session
group entirely out per fold. Evaluation weights sum equally per chirp within
session, and equally per session. ROC AUC measures ranking, not accuracy.
Separate exploratory fits for each population, not a deployable decision rule.

## Results

| Population | Events | D wins | P wins | Distinct D-positive chirps |
|---|---:|---:|---:|---:|
| All | 404 | 31 | 373 | 12 |
| Hard | 129 | 31 | 98 | 12 |
| Hard, DP chose P | 111 | 25 | 86 | 6 |

Complete-case comparison uses identical rows for all models (any available
median per feature): all 305, hard 91, hard DP-P 73. Group-weighted
out-of-fold ROC AUC:

| Model | All | Hard | Hard DP-P |
|---|---:|---:|---:|
| E | .782 | .741 | .725 |
| C | .848 | .395 | .517 |
| W | .722 | .634 | .641 |
| E+C | .833 | .835 | .909 |
| E+W | .780 | .752 | .727 |
| E+C+W | .843 | .825 | .878 |
| E+C+W+slope | .804 | .749 | .716 |
| E+C+W+P contrast | .848 | .806 | .849 |

Including missing features with fold-local median imputation and missing
flags on all eligible rows gives:

| Model | All | Hard | Hard DP-P |
|---|---:|---:|---:|
| E | .799 | .686 | .632 |
| E+C | .850 | .804 | .849 |
| E+C+W | .855 | .825 | .852 |

Hard case medians P-winner vs D-winner: E ratio .985 vs .942,
C ratio .743 vs .976, inverse width ratio 1.027 vs .894.
When DP chose P: .979 vs .900, .703 vs .966, 1.044 vs .316.
Width need not be smaller in the correct descent. Width addition is not
consistently useful; full-case and missing-value variants disagree slightly.
Restricting to hard events where BOTH branches have all four contrast
and width measurements (52 events) gives E .732, E+C .812, E+C+W .796.
Varying the manual winner margin (0.25 / 0.5 / 1 kHz) yields hard-case
imputed E+C AUC .878 / .804 / .956; respective event counts 153/129/88,
and D-positive chirp counts 19/12/6. Extreme scores on the smallest subset
are not reliable estimates of generalization.

## Caveats / next decision

Most hard cases (104/129) have preceding predicted slope under 5 kHz/ms;
only 2 descent-positive events in 5-15, 4 above 15. Adding slope as a simple
feature reduces pooled AUC. Do not infer that slope-adaptive tracking is
unhelpful from this small sample. The hard population has 5 positive session
groups; only three hard complete-case groups have both classes.
For E+C the mean unweighted within-session AUC is .751 for those three
(1.0, 1.0, .254); for hard DP-P, only one mixed-class complete-case
group exists and AUC there is .5. The apparently high pooled AUC for
that subset can be driven by inter-session differences.
Adjacent events are correlated. The slope, peak separation and manual
label definitions remain provisional; no production threshold is justified.
Seed-relative width and contrast are NOT collected by R03; do not claim
their incremental value is known.

R05: prioritize a conservative conditional E+C preference, compare with
width as an optional term (allow either sign), include a no-change baseline
and quantify gains/losses per chirp in full tracker replay with grouped
development evaluations. Explore the high-Evidence gate without imposing
a global monotonic Evidence-ratio preference (on hard cases it reverses).
Reserve validation/test for the later frozen rule.
Six targeted tests pass.
