# Alignment of descending FM fragments

This branch enables `check_gap_alignment` in `track_reassigned_ridge`.
Pass `check_gap_alignment=False` to replay the original tracking behavior.
The detector and the association of candidates with manual labels are unchanged.

After sub-bin localization and before edge completion, sample tuned Evidence
at the actual ridge positions. Look for at least three successive frames below
0.26 (the default dynamic program's break-even reward). Require five or six
supported points on each side with median Evidence at least 0.4.

For a gap to the left of the anchor, the track can turn upward before
Evidence drops below the cutoff. Fit the left slope on the six-frame
window with the highest summed Evidence, moving back by up to five frames.
Ties select the earliest window. Apply the support checks to the selected
window. If only five frames precede the gap, use all five. Keep the actual
gap edges for the bridge slope, midpoint and replay limit. Gaps to the
right of the anchor continue to use adjacent windows.

Fit two local Theil–Sen lines and compare their predicted frequencies at the
midpoint of the gap. Reject a bridge only if both slopes are negative, the
absolute bridge slope is below half the shallower absolute slope, and the
right prediction exceeds the left by more than the following margin in kHz.

    4 + 0.5 * span_ms * abs(slope_A - slope_B) + 2 * (MAD_A + MAD_B)

Slopes use kHz/ms. Each MAD is the median absolute frequency residual
around the fitted line. These are experimental thresholds. The guard targets
flat connections between displaced sweeps and leaves steep bridges alone.

Keep the anchor component. For a left cut, replay the global backward search
from the same anchor up to the gap midpoint. This lets the optimizer recover
onset points diverted by the discarded path. Preserve the existing right path
up to any right cut. Bound edge completion to prevent reconnection. The
discarded segment does not create another detection. The `gap_alignment`
diagnostic lists rejected gaps, fitted slopes, offsets and margins.

## Calibration against develop 77db994

On 37 calibration recordings, 401 of 493 references had a tracked match in
both runs. Three trajectories changed. Mean start score rose from 51.296
to 51.947 and mean tracking score from 91.522 to 91.646 among those 401
matches. Coverage and end scores stayed identical. A preliminary run using
FFT bin centers caught only one case. These results informed the choice of
variant and are exploratory. Independent validation is still needed,
especially for right cuts and naturally interrupted sweeps.
