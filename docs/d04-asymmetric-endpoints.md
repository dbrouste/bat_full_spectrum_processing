# D04.1a — Experimental asymmetric endpoints

The experiment is disabled by default. No production threshold is selected here.
Use `track_reassigned_ridge(..., experimental_endpoints=True,
experimental_left_snr_db=12, experimental_right_evidence_pct=50)` to opt in.
These explicit values are examples, not calibrated recommendations. Candidate
and group tracking forward these options through their existing keyword APIs.
The older `refine_endpoints` option remains the frequency refinement operation.

## Fixed provisional path

Tracking first builds an automatic dense path. In experimental mode only, edge
completion uses a permissive 0 dB SNR floor, independent of the two experimental
thresholds. Geometry, bounds, weak-tail and echo protections retain their existing
settings and execution order. Optional frequency refinement also runs before
asymmetric trimming. No manual reference is accepted or used in inference.

Local SNR and tuned Evidence are sampled by bilinear interpolation exactly on
this guarded dense path. Each harmonic is processed on its own path. Evidence is
normalized against the maximum sampled on this provisional path, frozen before
either endpoint is trimmed. An unrelated spectral peak cannot supply that maximum.

From the original seed, the left endpoint advances outward while absolute local
SNR remains supported. The right endpoint advances while Evidence remains above
the requested percentage of the frozen maximum. Missing support or a weak gap
stops traversal; it cannot reconnect to a later strong noise island. The output
is an unchanged contiguous slice of the provisional observations.

An unavailable or zero Evidence maximum, an unsupported seed, or insufficient
retained duration/points rejects the candidate explicitly (`None`). Diagnostics
record the rejection reason, thresholds, frozen maximum and retained indexes.
There is no silent fallback to the baseline. Disabled mode keeps the old output
and diagnostic schema. Annotation files and reserved test recordings are untouched.

## Validation scope

Synthetic checks cover independent left/right thresholds, a maximum removed by
left trimming, harmonic isolation, missing support, unavailable maxima, immutable
inputs, seed identity, existing guard order, a threshold-independent provisional
path, and disabled-mode equivalence. This implementation does not estimate useful
thresholds or demonstrate a corpus improvement. D04.1b remains a separate sweep.
