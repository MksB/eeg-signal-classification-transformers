# Dataset and preprocessing

## Dataset

The project uses **BNCI2014_001**, also known as **BCI Competition IV Dataset 2a**, loaded through MOABB.

| Property | Value |
|---|---:|
| Subjects | 9 |
| EEG channels used | 22 |
| Sampling rate | 250 Hz |
| Motor-imagery classes | 4 |
| Runs per session | 6 |
| Trials per run | 48 |
| Trials per subject/session | 288 |
| Trials per class/run | 12 |
| Trials per class/session | 72 |

The project class order and integer encoding are:

| Class name | Label index | Event code in preprocessing |
|---|---:|---:|
| `left_hand` | 0 | 1 |
| `right_hand` | 1 | 2 |
| `feet` | 2 | 3 |
| `tongue` | 3 | 4 |

The two sessions are referred to as `0train` and `1test`. The classical cross-session experiment trains on the first and evaluates on the second. The final EEGNet benchmark uses `0train` only.

## Model-input preprocessing

The reusable implementation is written in notebook 2 and reused in subsequent notebooks. The processing order is:

1. Load the six runs for one subject and session.
2. Copy each run and select the 22 EEG channels (`raw.pick(picks="eeg")`).
3. Filter each run independently with an FIR 8–30 Hz band-pass, using zero-phase filtering and the `firwin` design.
4. Extract the four motor-imagery event classes from the annotations.
5. Create cue-locked epochs from 0.5 to 3.5 seconds, inclusive.
6. Use `baseline=None` (no baseline correction) and `reject_by_annotation=True`.
7. Preserve subject, session, run, trial and event-sample information in epoch metadata.
8. Concatenate the six per-run epoch objects after filtering and epoching.
9. Save the MNE Epochs file plus trial-level metadata and a preprocessing configuration/provenance record.

At 250 Hz, the inclusive interval from 0.5 to 3.5 seconds contains 751 samples. A complete un-rejected session therefore has the expected shape `(288, 22, 751)`. In the EEGNet data adapter the shape becomes `(batch, 1, 22, 751)` and the signal values are converted from volts to microvolts.

Example output filename:

```text
data/processed/sub-01_ses-0train_epo.fif
```

The final M4.2 input-validation records report 288 epochs for each of the nine subjects, six run IDs, 22 EEG channels and 751 time samples.

## Why run-wise filtering matters

Runs are filtered independently before they are concatenated. The `run` value remains available in the metadata, allowing all evaluation splitters to keep complete runs together. The final EEGNet input is already filtered; EEGNet does not receive unfiltered broadband EEG.

The preprocessing uses zero-phase filtering for an offline analysis. This is not a causal streaming filter and has not been validated as a real-time processing chain.

## Exploratory notebooks are not the modelling preprocessing

The first exploration notebook creates visualisation epochs from 0 to 3 seconds after the event. That cell is for initial inspection and is not the 0.5–3.5 second modelling pipeline produced by notebook 2.

The exploration/PSD notebooks shade Mu as 8–12 Hz and Beta as 13–30 Hz for visual reference. The classical Bandpower feature extractor uses 8–13 Hz and 13–30 Hz. These are related but not identical definitions; the PSD shading is descriptive and is not the feature-extraction implementation.

## Output artifacts

The preprocessing workflow creates:

- an MNE Epochs FIF file for a subject/session;
- a trial-level CSV retaining class, run and trial metadata;
- a JSON configuration/provenance record, including the selected filtering and epoch parameters.

The public raw dataset is not bundled with the repository. Users must retrieve it through the documented MOABB workflow and comply with the dataset's terms.

## Related files

- Notebook: `notebooks/2_preprocessing.ipynb`
- Script: `src/02_preprocessing/preprocessing.py`
- Input validation and preprocessing provenance: `results/metadata/provenance/` and `results/metadata/configuration/`
- [Notebook guide](notebook_guide.md)
- [Reproducibility and provenance](reproducibility_and_provenance.md)
