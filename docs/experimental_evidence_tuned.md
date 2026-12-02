# Tuned evidence experiment

Base: Reassignment-v2, 88b0e1cb1928d8299e6e4d217c028dfed6064d3d.

The default tracking grid is fixed FFT 512 / hop 28. Explicit caller
overrides remain supported. Flattop window; reassignment SNR fade 10 to
23.5 dB; noise percentile 20; reassignment/STFT weights 0.7/0.3;
Gaussian sigmas (frequency,time) (0.9,0.5)/(0,0); offsets zero.
Upper clipping disabled; divide by 32; zero evidence where SNR < -20 dB.
The exported clip_db, gaussian_std and display_max are inactive because
clipping is disabled, the window is Flattop, and display contrast is UI-only.

DP and endpoint algorithms are unchanged. The changed evidence scale may
alter the effective balance between acoustic reward and geometric penalties.
Candidate-local floors and frame cropping can differ from a global display.
Benchmark against the original branch, especially short chirps and weak
signals, before promotion. The original resolution helper remains available
for explicit adaptive-grid selection.

## Experiment 02: no endpoint refinement

Default endpoint refinement is disabled in the tracker and both modelling entry points. Explicit opt-in remains available. Other stages and the tuned spectral evidence are unchanged. Compare against commit 4b2943e.
