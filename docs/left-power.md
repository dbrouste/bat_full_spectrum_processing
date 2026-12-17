# Leftward fork selection by cumulative reassigned power

`track_reassigned_ridge` and `track_reassigned_candidate` accept
`left_power_radius`. The default is 0, which measures the central frequency
bin. Set it to 1 to include one adjacent bin on each side, clipped at the
band edges. Set it to `None` to keep the original dynamic-programming winner.

The backward search keeps each path that set a new best score at a shorter
search horizon. A path qualifies as an alternative if its first three frames
are each at least 3 kHz from the original winner at the same times. This
experimental rule excludes simple truncations and short-lived differences.
It can miss branches that never win at any horizon.

Before sub-bin refinement, the tracker sums linear reassigned power along
each qualifying path and multiplies by the frame interval in seconds.
The common suffix contributes equally. The original path wins ties with
alternatives. The criterion measures relative spectral energy in the
analysis window. Its values are not calibrated in joules.

Each backward search adds an entry to `diagnostics["left_power"]` when
enabled and a path was found. A replay after gap alignment can add a second
entry. Each entry records the radius, number of qualifying alternatives
(`forks`), decision (`changed`), integrated powers (`before`, `after`) and
frame counts (`n_before`, `n_after`). Subsequent endpoint processing can
still change the final trajectory.

## Calibration against da3db48

Adaptive V4 and square-normal matching yielded 401 tracked associations
among 493 manual references from 37 recordings. Each radius changed 12
trajectories. For each radius, six tracking scores improved and six fell.

| Mean on the 401 common tracks | Previous | Radius 0 | Radius 1 |
| --- | ---: | ---: | ---: |
| Start | 51.947 | 51.609 | 51.685 |
| Tracking | 91.903 | 91.886 | 91.885 |
| Tracking on covered normals | 96.581 | 96.625 | 96.637 |
| Evidence-weighted tracking on covered normals | 97.143 | 97.169 | 97.175 |
| Coverage | 94.825% | 94.763% | 94.751% |
| End | 31.132 | 31.132 | 31.132 |

The new default can recover steep onsets in place of long flat connections.
On this calibration sample it also shortened some correct onsets. The small
gain on covered normals came with lower coverage and lower mean start and
overall tracking scores. These results have no independent test-set validation.
