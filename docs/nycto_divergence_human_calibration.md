# Nycto human-reviewed calibration

115 matched final app tracks were reviewed by the user: 33 positives and 82 negatives.
The original V2 gives TP=29, TN=76, FP=6, FN=4.
A 912-configuration grid over peak/growth thresholds, relative slope, elapsed growth
interval and relative chirp position (fixed agreement .5 kHz_eq, rate >=2 kHz_eq/ms,
manual descending >=1 kHz/ms) was scored by balanced accuracy.
The best configuration with tie-breaking toward the V2 defaults changes only
relative_horizontal from .65 to .4: TP=29, TN=77, FP=5, FN=4.
Five contiguous within-WAV folds with threshold selection on the other four
give aggregate TP=29, TN=72, FP=10, FN=4; not independent biological validation.
Retain V2 default .65; use backward_options={"relative_horizontal": .4}
for the experimental Nycto-calibrated candidate.
Four false negatives: 164, 165, 182, 444.
Five false positives: 108, 167, 168, 258, 262.
Neither configuration is a production tracker modification.
Local human labels and predictions: visual_review/decisions.csv and calibrated_predictions.csv.
26 unmatched manual chirps excluded from this calibration.
