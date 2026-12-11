# Descending ridge diagnostics (R01/R02)

Experimental, read-only. No decision or default changed.

Call track_reassigned_ridge(..., diagnostics=detail, ridge_branch_diagnostics=True).
Read detail["ridge_branch_diagnostics"]. It contains the actual rolling DP
horizon, events on the retained rightward raw DP path, and the candidate
continuations with each point's Evidence and normal profile measurements.
The global DP mode is explicitly unsupported by this observer.

- A potential branch is a reachable, positive local maximum in the next
  frequency column. Nearby maxima within one bin are merged, preferring the
  higher original DP score. Continuation means the distinct maximum closest
  to the preceding committed velocity (or inferred seed velocity); the
  descending alternatives start at a larger downward velocity. This is a
  provisional operational definition, not a biological classification.
- Each alternative is replayed with the original DP costs and best future
  transitions for the same horizon (four frames by default). The actually
  selected transition is included even if it is not a distinct peak.
- Evidence is the actual unclipped tracker score (positive dB contrast / 32);
  ratios compare scores, not acoustic power. Contrast is local peak minus
  the mean of the two median flank levels; width is FWHM above that floor.
  Normal coordinates use 0.5 ms = 5 kHz, sampling +/-5 kHz-equivalent;
  the peak may move up to 0.625 kHz-equivalent from the candidate center.
  Flanks span 3.5 to 5 kHz-equivalent on each side. Invalid or censored
  measurements are null, not zero. These settings are provisional.
- Candidate summaries are medians of available per-frame measurements,
  with counts; the application compares medians against the continuation.
  No new score or threshold is applied.

R03+: collect real bifurcations on the development annotations, evaluate
the candidate labels, inspect sensitivity to the profile radius and
minimum peak separation, compare evidence/contrast/width individually and
jointly, then optimize and validate on independent data. Do not tune on
reserved test sessions.
