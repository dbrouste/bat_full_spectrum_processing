# R03 - Descending ridge corpus measurements

Completed 2026-12-12 on NucBox_K8. Processing revision: 8db691b65ad03ab7961fff4b40b7ffe10189c4a5.
Frozen D03 development manifest SHA-256: 1c5140c90f2c86eedc2873eb1a1a72d92cd6d5904a1e2f485b315c0f82f3f183.
Only the 78 positive WAVs (795 validated manual chirps) among 396 development WAVs were processed. 318 negatives are outside this branch-comparison study. Validation and historical test cohorts were not read. No tracking decisions were changed.

## Collection

Adaptive V4 detector, original rolling four-frame DP, exact Evidence tuned. Candidate/reference matching uses square_normals_v1. Manual annotations only label the measurements, never seed the tracker. Each branch event is labeled using mean vertical frequency error at the same four times on the manual PCHIP, requiring origin error <=3 kHz, winner error <=3 kHz, and advantage >=0.5 kHz over the second-best candidate. These are provisional label criteria, not tracking thresholds.

| Item | Count |
|---|---:|
| Detector candidates in positive WAVs | 3994 |
| Matched manual chirps | 604 |
| Successfully tracked matches | 603 |
| Tracking exceptions | 0 |
| Branch events | 1472 |
| Candidate rows | 3456 |
| Complete contrast and width for every candidate in event | 1188 |
| Labeled events | 410 |
| Continuation preferred | 373 |
| Descending preferred | 31 |
| Other preferred | 6 |
| Ambiguous | 89 |
| After manual end | 801 |
| Horizon not entirely inside reference | 167 |
| Origin off reference | 5 |

Original DP selected the labeled best candidate in 372/410 events (90.7%): 361/373 continuation, 5/31 descent, 6/6 other. The 31 descending labels are concentrated in 12 chirps, 10 WAVs and 5 session groups; all labeled events cover 84 chirps and 10 session groups. The 801 post-end events cannot identify a valid descending path from the manual annotation; use for a separate stop study.

## Preliminary descriptive ratios (not optimized)

Compare the descending alternative with the highest original DP gain against continuation. This selection does not use the manual annotation. For the 31 descending-winner events it is also the manually closest candidate in every case.

| Ratio | Continuation winner: n, median [Q1,Q3] | Descending winner: n, median [Q1,Q3] |
|---|---|---|
| Evidence D/P | 373, 0.124 [0.067,0.936] | 31, 0.942 [0.887,0.994] |
| Contrast D/P | 317, 0.124 [0.042,0.492] | 31, 0.976 [0.901,1.040] |
| Width P/D | 274, 1.174 [0.982,1.926] | 31, 0.894 [0.309,0.961] |

Narrowness alone is not supported as a positive preference in this sample. Some widths and contrasts are missing. Adjacent events share candidate frames and are not independent; any subsequent fit or validation must group by chirp and session and test sensitivity to the provisional label rules. Do not use these descriptive medians as operating thresholds. No claim of improved tracking until full trajectory replay.

## Reproduction

Run from the processing checkout, with chirp_geometry available:

    python -m benchmark.ridge_branch_corpus --manifest <frozen-development.csv> --snapshot <D03-snapshot> --output <new-output-dir> --workers 6

The collector checks hashes for each selected WAV and annotation snapshot, and refuses manifests containing any non-development row. It exports per-WAV events.jsonl (including all per-frame candidate measurements), branch_candidates.csv, protocol.json, and summary.json. Raw results remain local in Python-data/r03-descending-ridge-20261212-v1.

Four targeted corpus and diagnostic tests passed. R04 remains to assess discriminatory power under grouped resampling, including high-Evidence hard negatives, missing values, and slope dependence before any change to DP.
