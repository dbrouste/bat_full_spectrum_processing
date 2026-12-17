# Bat Full Spectrum Processing

Python tools for full-spectrum bat-call processing, manual annotation, chirp detection, ridge reconstruction/modelling, diagnostics, and benchmarking.

The project is currently being developed around a manually annotated ground-truth dataset so that detector and curve-reconstruction changes can be evaluated objectively.

## Current status

Implemented and actively used:

- interactive manual chirp annotation on WAV spectrograms;
- recursive WAV discovery and resumable JSON annotation storage;
- Plotly/Dash spectrogram navigation with zoom/pan;
- PCHIP interpolation through manually selected chirp points;
- optional +45° spectrogram snap when placing points;
- SNR/blob chirp detection with several detector generations;
- time/frequency non-maximum suppression and duplicate filtering;
- detector-informed ridge initialization;
- adaptive ridge-tracking step for longer / lower-frequency calls;
- structured processing diagnostics for rejected or truncated curves;
- detection and curve benchmark metrics.

Still under development:

- final ridge API;
- higher-level feature extraction;
- [ ] **Linear Frequency Cepstral Coefficients (LFCC)** — implement per-chirp extraction in `bat_analysis/features.py` with configurable linearly spaced frequency filters (ultrasonic band bounded by Nyquist), frame length/hop, number of filters and coefficients; export frame-level coefficients and fixed-length per-chirp summaries (mean/std); evaluate on annotated calls for robustness to SNR, gain and duration, and compare clustering/classification performance against existing geometric features and MFCCs without changing the detection/tracking defaults;
- final chirp-shape modelling / parameterization;
- complete automated benchmark workflow.

## Repository structure

```text
bat_analysis/
    bfsp_clean_patched.py       # current patched legacy processing core
    detection.py                # chirp detector API + adaptive detector versions
    modelling.py                # detector-seeded ridge reconstruction
    processing_diagnostics.py   # structured failure/stop diagnostics
    spectrogram.py              # WAV reading and spectrogram generation
    ridge.py                    # future ridge API
    features.py                 # future feature extraction API

annotation/
    app.py                      # Dash/Plotly manual annotator
    snap.py                     # +45° display-space snap
    storage.py                  # resumable JSON annotation storage
    __init__.py

benchmark/
    detection_metrics.py
    curve_metrics.py

notebooks/
    annotation.ipynb
    Comparaison_main_Reassignment_Colab.ipynb  # Colab: Reassignment vs Reassignment-v2
```

### Comparer les branches Reassignment dans Colab

Le notebook [Comparaison_main_Reassignment_Colab.ipynb](notebooks/Comparaison_main_Reassignment_Colab.ipynb)
clone séparément les branches `Reassignment` et `Reassignment-v2`, affiche leurs
trajectoires en vert et bleu sur un spectrogramme Plotly (palette Magma), et
permet d'inspecter un chirp avec les vues de suivi et d'évidence.

Ouvrir le notebook dans Google Colab, exécuter les cellules dans l'ordre, puis
sélectionner le WAV à analyser. Le notebook actualise les deux branches lors
de chaque nouvelle session, et affiche les identifiants des commits utilisés.

## Installation

### Laboratoire de benchmark local (Windows)

Le premier socle multiprocessus (indexation WAV/JSON, cache par WAV, historique
SQLite et rapport HTML hors ligne) est décrit dans
[`docs/LABORATOIRE_AUTONOME_WINDOWS.md`](docs/LABORATOIRE_AUTONOME_WINDOWS.md).
Il réutilise le benchmark SNR existant ; l'optimisation Optuna, l'agent IA et
le score géométrique spécifié sont prévus pour les phases suivantes.


Clone the repository and install the main dependencies:

```bash
pip install -r requirements.txt
```

The current legacy/modelling pipeline also imports `librosa`. If it is not already installed in your environment:

```bash
pip install librosa
```

## Shared square-normal geometry (Bat-Chirp-Laboratory)

The chirp geometry code has a single source of truth in the sibling
[Bat-Chirp-Laboratory](https://github.com/dbrouste/Bat-Chirp-Laboratory)
repository, package `chirp_geometry`. It calibrates the manual chirp as
a square in time–frequency coordinates and measures errors along local
perpendiculars in geometric `kHz_eq`, independently of the display zoom.
The predicted chirp never determines the normalization.

For direct benchmarking from this repository, install the shared module
in your active Python environment (with both repositories cloned as siblings):

```powershell
python -m pip install -e ..\Bat-Chirp-Laboratory
python -m benchmark.reassignment_detector_seeds manual.json D:\Bat\WAV --geometry-mode square_normals_v1
```

The default direct CLI remains `vertical_legacy` to preserve existing uses.
`Bat-Chirp-Laboratory` explicitly selects `square_normals_v1` by default.
The legacy `*_khz` errors remain **vertical frequency diagnostics**, while
new `*_khz_eq` errors represent square-normal distances. SNR tolerances
of 3–5 `kHz_eq` are **provisional**, not empirically calibrated.
`benchmark.compare_reports` refuses comparisons between incompatible
scoring protocols. The complete extension/fragmentation penalties are not
yet included in the geometric evaluator.

## Manual annotation tool

The annotator is currently the main tool used to build the ground-truth dataset.

### Launch from Jupyter

From the repository root:

```python
%load_ext autoreload
%autoreload 2

from annotation import run_annotator

WAV_FOLDER = r"D:\Bat\WAV"
ANNOTATIONS_FILE = r"D:\Bat\bat_chirp_annotations.json"

app = run_annotator(
    folder=WAV_FOLDER,
    annotations=ANNOTATIONS_FILE,
    fmin_khz=20,
    fmax_khz=180,
    db_floor=-90,
    jupyter_mode="external",
)
```

The WAV folder is searched recursively.

Files are presented in a deterministic shuffled order. Already annotated files are kept in the queue, but unprocessed files are presented first. Annotation state is written to JSON so a session can be stopped and resumed.

### Annotation controls

The spectrogram is interactive. Use the Plotly toolbar or mouse wheel to zoom and pan.

Typical workflow:

1. Click **New chirp**.
2. Click the chirp start point and end point.
3. A PCHIP curve is drawn between the selected points.
4. Use **Add point** where the PCHIP curve does not follow the visible ridge.
5. Use **Move point**, **Delete point**, or **Undo** when needed.
6. Optional **Snap +45°** moves a click toward the strongest spectrogram value along a +45° line in display coordinates.
7. Click **Finish chirp**.
8. Add other chirps present in the WAV if necessary.
9. Click **Validate & next**.
10. Use **No chirp** for a true negative WAV.
11. Use **Ignore / unusable** for files that should not enter the benchmark.

The lower dB display limit can be adjusted interactively with the **dB floor** field.

## Spectrograms

Spectrogram generation is exposed through:

```python
from bat_analysis import compute_spectrogram
```

The annotation application currently uses this shared implementation, so the spectrogram shown during manual annotation is generated by the same project code used elsewhere.

## Chirp detection

The public detector is:

```python
from bat_analysis.detection import detect_chirps
```

It returns a list of `Detection` objects containing:

- `t_start_ms`
- `t_end_ms`
- `peak_time_ms`
- `peak_freq_khz`
- `score`

Example:

```python
import soundfile as sf
from bat_analysis.detection import detect_chirps

y, sr = sf.read("recording.wav")

detections = detect_chirps(y, sr)  # adaptive_v4 by default

for d in detections:
    print(d)
```

`adaptive_v4` is the default detector mode when `slope_filter_mode` is omitted.
For reproducible comparisons with earlier detectors, pass an explicit mode, e.g.
`slope_filter_mode="legacy"`.

### Detector modes

`detection.py` currently exposes several generations so changes can be benchmarked against previous behaviour:

- **legacy** — historical SNR/blob detector;
- **adaptive_lowfreq** — legacy-compatible detector with an additional shallow low-frequency branch;
- **adaptive_v2** — general + low-frequency branches with time/frequency NMS;
- **adaptive_v3** — v2 plus a high-frequency recovery branch and bounding-box duplicate filtering;
- **adaptive_v4** — current conservative refinement developed after freezing a grouped development/hold-out split. On Reassignment-v2, the minimum general-blob width is 1.33 ms (previously 1.5 ms) to improve short, steep FM-call recall. The previous behaviour remains available via `v4_general_min_width_ms=1.5`.

The older modes are intentionally retained to make regression testing possible.

## Ridge reconstruction / chirp modelling

The current modelling entry point is:

```python
from bat_analysis.modelling import process_full_spectrum
```

Compared with the historical implementation, the current pipeline can use detector information to initialize the ridge near the detected frequency instead of always starting from the globally strongest spectral component.

This is particularly useful when fundamentals, harmonics, or simultaneous calls are present.

Grouped tracking applies [H2 endpoint cleanup](docs/diagnostic-h2.md) by default
before stitching. Set `cleanup_h2=False` in `track_and_group_candidates` for
comparisons with the original dense tracks.

The modelling code also uses an adaptive tracking step bounded between 40 and 60 microseconds. Longer and low-frequency calls can therefore be followed with fewer iterations while short/steep calls keep the finer historical step.

For Flattop reassignment, detector-provided time bounds receive **1.5 ms
of tracking search margin on each side**, rising smoothly to 2.0 ms for
detected durations at or below 1 ms. The detector's bounding box may include
only the strongest part of a descending FM call; the wider search can recover
an earlier portion of a steep chirp. Unbounded tracking retains its original
1.0 ms margin. Explicit `search_margin_ms` overrides remain supported. No
manual annotation is used during tracking.

After tracking and frequency refinement, a conservative right-tail check
stops a descending FM ridge when it **rebounds sharply and persistently**
onto an echo. It requires an established frequency drop and at least five
following observations, so small endpoint fluctuations are preserved. The
option `trim_echo_rebound=False` disables this check for comparisons; the
benchmark accepts `--no-echo-trim` to reproduce the previous behavior.

Example using a detector candidate:

```python
from bat_analysis.detection import detect_candidates_snr_blobs
from bat_analysis.modelling import process_full_spectrum

candidates = detect_candidates_snr_blobs(
    y,
    sr,
    slope_filter_mode="adaptive_v4",
)

candidate = candidates[0]

diagnostics = {}

curve = process_full_spectrum(
    y,
    sr,
    time_mid=candidate["time_mid"],
    duration=candidate["duration"],
    seed_freq_hz=candidate["peak_freq_hz"],
    broad_fm_seed_freq_hz=candidate.get("broad_fm_seed_freq_hz"),
    broad_fm_seed_slope_hz_per_ms=candidate.get("coarse_seed_slope_hz_per_ms"),
    diagnostics=diagnostics,
)
```

## Processing diagnostics

`bat_analysis/processing_diagnostics.py` is used to understand why a detected chirp fails during curve reconstruction.

Diagnostics include structured stop/failure reasons such as:

- failed initial extrapolation;
- Gaussian fit / offset limits;
- insufficient amplitude;
- excessive frequency correction;
- excessive trend angle;
- lack of monotonic time progress;
- maximum-iteration guard;
- chunk boundaries.

The goal is to make algorithm changes measurable instead of adjusting thresholds from visual inspection alone.

## Benchmarking

The `benchmark/` package currently contains metrics for two separate questions:

1. **Detection** — was the chirp detected at the correct time?
2. **Curve reconstruction** — how closely does the reconstructed frequency/time curve match the manual annotation?

Keeping these stages separate makes it possible to distinguish detector errors from ridge/modelling errors.

### SNR-weighted benchmark (Reassignment-v2)

The end-to-end benchmark uses the same Adaptive V4 detector and Flattop
reassignment tracker as the application. Manual annotations are **only** used
for matching/scoring: they are never used to seed the detector or tracker.
Ground truth requires both `source: "manual"` and `status: "validated"`.
Automatic proposals, even if accidentally marked validated, and manual drafts
are excluded. Unmatched manual chirps still appear in the JSON report.

```bash
python -m benchmark.reassignment_detector_seeds \
  /path/to/annotations.json /path/to/wav_folder \
  --output reassignment_v2.json
```

For each manual chirp, the benchmark calculates an independent SNR profile on
its PCHIP reference trajectory using a fixed **Flattop 512 / hop 64 STFT** and
a frequency-specific median noise floor. This reference stays the same when
the tracker changes. The allowed frequency error is interpolated continuously:

| Local SNR | Frequency tolerance |
| --- | ---: |
| 15 dB or lower | 5 kHz |
| 25 dB | 4 kHz |
| 35 dB or higher | 3 kHz |

The report includes the maximum/90th-percentile SNR, raw error in kHz,
mean error divided by the local SNR tolerance, fraction of reference times
within tolerance, time coverage, and start/end errors. Scores cover the full
manual interval, including missing endpoints. Detection precision/recall and
failed tracking remain distinct from the frequency scores. The report also
groups recall by peak SNR and offers a **full-pipeline within-tolerance score**
that counts missed manual chirps as zero, so excellent fits on a small subset
cannot hide poor detector recall. The originating
Git commit is saved in report metadata.

**Missed-call importance:** benchmark recall is also weighted by each
validated manual chirp's maximum SNR: weight 0.2 at or below 15 dB, rising
linearly to 1.0 at or above 35 dB. Weak calls therefore still count, but
missing a high-SNR call incurs a larger penalty. These weights affect
**evaluation only**: manual annotations never influence automatic detection.
The minimum weight can be adjusted via `--low-snr-weight 0.2` (the default).

To compare both detector settings on the same commit, the benchmark can
reproduce the former 1.5 ms minimum blob width:

```bash
python -m benchmark.reassignment_detector_seeds \
  /path/to/annotations.json /path/to/wav_folder \
  --general-min-width-ms 1.5 --output previous_detector.json
python -m benchmark.reassignment_detector_seeds \
  /path/to/annotations.json /path/to/wav_folder \
  --output current_detector.json
```

To compare two runs of this benchmark (for example before and after a
Reassignment-v2 change), keep the WAV/annotation dataset and settings the same:

```bash
python -m benchmark.compare_reports baseline.json modified.json \
  --output comparison.json --html comparison.html
```

The HTML page interactively plots each shared manual chirp's peak SNR against
the normalized error before and after. `comparison.json` records improvements,
regressions, gained/lost matches, and per-chirp deltas. Both input runs must
contain the SNR-weighted fields to compare those particular scores.

The numeric SNR is an estimate relative to that WAV's STFT noise floor, not an
absolute calibrated acoustic SNR. Do not compare it against a different SNR
estimator without recalibration.

## Ground-truth strategy

Manual annotations are intentionally sparse:

- mark the start and end of a chirp;
- add only enough intermediate points for the PCHIP curve to follow the visible ridge;
- annotate multiple chirps independently when several calls are present.

The resulting dataset is intended to support:

- detector precision/recall evaluation;
- temporal localization error;
- frequency localization error;
- ridge reconstruction error;
- regression testing between algorithm versions;
- later chirp-shape modelling and clustering.

## Development principle

Changes to detection or modelling should be benchmarked against the manually annotated dataset before replacing the previous implementation.

The legacy and intermediate detector modes are therefore kept in the repository as explicit comparison baselines.
