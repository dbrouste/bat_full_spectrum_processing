# Alignment of descending FM fragments

This branch enables `check_gap_alignment` in `track_reassigned_ridge`.
Pass `check_gap_alignment=False, cone_khz_per_ms=None` to disable both
the alignment check and the bidirectional search cone.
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
diagnostic lists rejected gaps, with slopes, offsets and margins for geometric cuts.

## Isolated support inside a left gap

If the original checks make no cut, retry the geometric check when one
supported frame follows at least three consecutive weak frames and the next
frame is weak and strictly before the anchor. Treat each such isolated frame
as zero Evidence for this retry only. This gives the slope fit a chance to
use the supported flank beyond the entire gap. The same slope, offset and
minimum duration checks still apply. The original Evidence, the level check
and the search cone remain unchanged.

## Faint fragments before a gap

An aligned fragment can still be separated from the main sweep by a long
dropout. With `check_gap_alignment=True`, scan left from the anchor after
the geometric check. For an internal run of more than `max_gap_frames=3`
consecutive frames below 0.26 Evidence, compare the peak STFT amplitudes
on the original ridge before and after the gap, excluding the gap itself.
Use the closest qualifying gap whose removal leaves at least five points
and meets the minimum duration.

    relative_db = 20 * log10(left_peak / main_peak)

Replay the left side if this value is strictly below `left_fragment_min_db=-35`.
The cut diagnostic includes `gap_frames` and `relative_db`. Pass
`left_fragment_min_db=None` to restore the behavior of 673362b.

On the frozen D03 development cohort, the filter changed six of 4,693
tracked candidates. All six lacked a matched manual reference. The 603
tracked manual matches were identical, so this comparison cannot establish
an accuracy gain. The threshold was chosen from an observed failure case.

## Bidirectional search cone

The tracker uses `cone_khz_per_ms=20` by default in both directions.
Pass `cone_khz_per_ms=None, left_fragment_min_db=None` to restore the behavior of a2e9d6a.
For the fixed-width left-only experiment, also set `left_gap_radius_khz=3`.

Use the last five supported points to estimate a least-squares slope.
Project from the last observation in the search direction. At elapsed
time d milliseconds the half-width is d times the configured rate in
kHz. The cone is narrow near its apex and widens across a dropout.

For an internal run of at least three frames below 0.26, require five
consecutive supported frames on the anchor side. Constrain the missing
frames and the first possible reconnection. If the existing path leaves
the cone, replay the affected direction with the preceding path fixed.
The right replay uses global optimization over the original right span.
The left replay is applied after the tail checks to avoid changing the
end solely because the length of the left segment changed.

For edge completion, a new point must pass the existing SNR check and
reach 0.26 Evidence before it updates the five-point fit. The STFT
search retains its 10 kHz outer limit. Without five supported points
there is no cone extension. A point already in the original path is
not an extension candidate. This mode does not enable the V1 stop rule.

Compared with a2e9d6a on 401 calibration matches, rate 20 changed 20
trajectories. Mean start, end and tracking scores went from 51.693,
31.294 and 92.108 to 52.378, 31.721 and 92.125. An otherwise identical
fixed ±3 kHz search in both directions scored 52.065, 31.709 and 92.120.
The differences are exploratory and include individual regressions.

## Calibration against develop 77db994

On 37 calibration recordings, 401 of 493 references had a tracked match in
both runs. Three trajectories changed. Mean start score rose from 51.296
to 51.947 and mean tracking score from 91.522 to 91.646 among those 401
matches. Coverage and end scores stayed identical. A preliminary run using
FFT bin centers caught only one case. These results informed the choice of
variant and are exploratory. Independent validation is still needed,
especially for right cuts and naturally interrupted sweeps.
