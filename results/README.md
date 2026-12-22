# EEG Motor-Imagery Classification: Results

This directory contains the organized figures, result tables and provenance records produced by the project **EEG Motor-Imagery Classification: Classical ML vs. EEGNet**. The shared sample input files are stored separately in the repository-level `../data/` directory.

The results are grouped by experiment and evaluation protocol. The original numerical outputs are preserved; selected headline charts have been re-rendered with English labels from the archived CSV tables so that the GitHub presentation is consistent. The supplied source images for those re-rendered charts are retained in `figures/_source_original/`.

## Repository structure

```text
results/
├── README.md
├── docs/
│   ├── FIGURE_CATALOG.md
│   ├── TABLE_CATALOG.md
│   └── METHODOLOGY_AND_PROVENANCE.md
├── figures/
│   ├── classical_ml/
│   ├── csp_interpretability/
│   ├── eegnet/
│   ├── model_comparison/
│   └── _source_original/
├── tables/
│   ├── classical_ml/
│   ├── csp_interpretability/
│   ├── eegnet/
│   └── model_comparison/
└── metadata/
    ├── audit/
    ├── configuration/
    ├── provenance/
    └── manifests/
```

## Dataset and task

- Dataset: BNCI2014_001 / BCI Competition IV Dataset 2a.
- Participants: 9 subjects.
- Signals: 22 EEG channels sampled at 250 Hz.
- Classes: left hand, right hand, feet and tongue motor imagery.
- Training session: `0train`; 288 epochs per subject over six runs.
- Epoch window recorded for the model input: 0.5–3.5 seconds, 751 samples.
- Preprocessing documented in the project: 8–30 Hz band-pass filtering and epoch extraction. File-level preprocessing sidecars and hashes were not present in the supplied result archive; see [methodology and provenance](docs/METHODOLOGY_AND_PROVENANCE.md).

## Main results

### Classical within-session baselines

The within-session evaluation uses Leave-One-Run-Out (LOGO) validation. Each subject has six folds, with one run held out for testing in each fold. The following table reports the equal-weighted mean and sample SD across nine subjects.

| Model | Mean accuracy | SD between subjects |
|---|---:|---:|
| Bandpower + LDA | 53.55% | 11.84 pp |
| Bandpower + SVM | 42.82% | 9.03 pp |
| CSP + LDA | 60.30% | 15.74 pp |
| CSP + SVM | 60.22% | 17.42 pp |

The subject-level and fold-level tables are available under [`tables/classical_ml/within_session/`](tables/classical_ml/within_session/). The original subject-specific confusion-matrix figures are in `figures/classical_ml/within_session/per_subject/`.

### Classical cross-session evaluation

Classical models were trained on `0train` and evaluated on `1test`. This is a separate protocol and should not be compared as if it were the same evaluation as within-session LOGO.

| Model | Accuracy mean ± SD | Macro-F1 mean ± SD |
|---|---:|---:|
| Bandpower + LDA | 52.43 ± 13.68% | 51.40 ± 13.79% |
| Bandpower + SVM | 43.67 ± 11.29% | 42.17 ± 11.07% |
| CSP + LDA | 57.95 ± 12.85% | 54.78 ± 14.72% |
| CSP + SVM | 56.87 ± 11.42% | 53.60 ± 13.00% |

### EEGNet final within-session benchmark (M4.2)

The corrected aggregation first averages the five seeds within each subject and then computes the group mean and sample SD across the nine subjects.

| Metric | Mean across subjects | SD between subjects |
|---|---:|---:|
| Accuracy | 70.33% | 0.87 pp |
| Balanced accuracy | 70.33% | 0.87 pp |
| Macro-F1 | 69.64% | 0.89 pp |

Seven of nine subject-level mean accuracies are at least 70%. The 70% line used in some plots is a **project-specific target**, not a universal performance standard. Mean within-subject seed SD is 1.95 pp for accuracy and 2.10 pp for macro-F1. Seeds are repeated initializations, not independent participants.

### EEGNet class-level performance

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Left hand | 80.91% | 62.78% | 70.70% |
| Right hand | 68.69% | 90.31% | 78.03% |
| Feet | 61.27% | 50.43% | 55.32% |
| Tongue | 71.64% | 77.81% | 74.60% |

The pooled confusion matrix includes repeated predictions for the same underlying trials across five seeds. It is a descriptive summary of error patterns; the 12,960 prediction rows are not 12,960 independent EEG epochs.

## Key figures

### Classical baselines

![Classical within-session group accuracy](figures/classical_ml/within_session/group/group_accuracy_mean_sd.png)

![Classical within-session subject accuracy](figures/classical_ml/within_session/group/subject_accuracy_by_model.png)

### CSP interpretability

![Aligned group CSP topographies](figures/csp_interpretability/group_level/group_mean_csp_topomaps.png)

### EEGNet evaluation

![EEGNet pooled confusion matrix](figures/eegnet/evaluation/pooled_confusion_matrix.png)

![EEGNet accuracy by subject and seed](figures/eegnet/evaluation/subject_accuracy_by_seed.png)

### Final within-session comparison

![Within-session classical vs EEGNet accuracy](figures/model_comparison/within_session_classical_vs_eegnet_accuracy.png)

See the [figure catalog](docs/FIGURE_CATALOG.md) for all 33 main figures and their scope, and the [table catalog](docs/TABLE_CATALOG.md) for the numerical files.

## Interpretation and limitations

- EEGNet's within-session group accuracy is approximately 10.03 percentage points above CSP + LDA and 10.11 points above CSP + SVM in the documented paired comparison. These are descriptive differences, not statistical significance tests.
- EEGNet is not better than CSP for every subject: it has higher accuracy than CSP + LDA and CSP + SVM on five of nine subjects in the paired comparison.
- EEGNet was not evaluated under the cross-session 0train-to-1test protocol in this archive. No cross-session EEGNet superiority claim is supported.
- The M4.2 audit checked 12,960 OOF predictions, 45 subject/seed groups, six folds per group and 270/270 checkpoint loads. It found no duplicate prediction keys or fold/history consistency errors.
- The preprocessing sidecar paths and hashes are missing for all nine subjects; raw FIF files are not included. The reconstructed run configuration distinguishes directly recorded fields from values recovered from the reviewed source snapshot. It is not a verbatim runtime dump.

For details, see [methodology and provenance](docs/METHODOLOGY_AND_PROVENANCE.md), [audit outputs](metadata/audit/) and [configuration records](metadata/configuration/).

## Using the files

- PNG files are presentation-ready figures.
- CSV files can be opened in Python, R, Excel or other tabular tools.
- JSON files preserve configuration, audit and provenance data.
- The SHA-256 manifest in `metadata/manifests/` records checksums for the packaged files.

All paths in the documentation are relative to this results directory.
