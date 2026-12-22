# Classical machine-learning methods

## Scope

Milestone 3 establishes four subject-specific classical reference pipelines for the four motor-imagery classes. It does not train on a subset of subjects and test on previously unseen subjects.

## Input data

All four pipelines use the model-input epochs described in [Dataset and preprocessing](dataset_and_preprocessing.md): 22 EEG channels, 250 Hz, 8–30 Hz filtering and epochs from 0.5 to 3.5 seconds.

## Feature extraction

### Bandpower

Welch's method estimates the power spectral density for each channel. The feature extractor integrates power in two bands:

- Mu: 8–13 Hz
- Beta: 13–30 Hz

With 22 channels and two bands, each trial produces 44 features. Features are standardised with `StandardScaler` inside the model pipeline.

### Common Spatial Patterns (CSP)

CSP learns spatial projections using class-dependent signal variance. The benchmark configuration uses four components and log component-power features. The code configuration is:

- `n_components=4`
- `reg=None`
- `log=True`
- `norm_trace=False`
- `component_order="mutual_info"`

CSP is data-fitted and therefore belongs inside the scikit-learn pipeline. It is fitted on each training fold only and then applied to the held-out run.

## Classifiers and pipelines

| Model | Feature transformation | Classifier configuration |
|---|---|---|
| Bandpower + LDA | Welch log-bandpower, 44 features; `StandardScaler` | LDA with `solver="lsqr"`, `shrinkage="auto"` |
| Bandpower + SVM | Welch log-bandpower, 44 features; `StandardScaler` | RBF SVM, `C=1.0`, `gamma="scale"`, `class_weight="balanced"` |
| CSP + LDA | 4-component CSP with log power; `StandardScaler` | LDA with `solver="lsqr"`, `shrinkage="auto"` |
| CSP + SVM | 4-component CSP with log power; `StandardScaler` | RBF SVM, `C=1.0`, `gamma="scale"`, `class_weight="balanced"` |

All learned transformations, including `StandardScaler` and CSP, are fitted within the relevant training fold. No outer test run is used to fit them.

## Within-session evaluation

The primary classical benchmark uses the six runs in session `0train` as groups for Leave-One-Group-Out (LOGO):

- five runs / 240 trials are used for training;
- one run / 48 trials is used for testing;
- the procedure is repeated for all six runs;
- each trial receives one out-of-fold prediction per model.

Each run contains 12 trials per class. Consequently, every test fold is balanced, and each subject's pooled out-of-fold set contains 72 trials per class. Accuracy and balanced accuracy therefore coincide for these subject-level pooled predictions.

This evaluates generalization to an unseen run from the same person and session. It is not cross-subject generalization.

## Cross-session evaluation

A separate fixed-protocol evaluation trains on all 288 epochs in `0train` and tests on the 288 epochs in `1test`, separately for each subject. Model transformations are fitted on `0train`; the second session is only transformed and evaluated.

Only the four classical models have this cross-session result. EEGNet was not evaluated under this protocol.

## Within-session results

Mean and sample SD across the nine subject-level accuracies:

| Model | Mean accuracy | SD between subjects |
|---|---:|---:|
| Bandpower + LDA | 53.55% | 11.84 pp |
| Bandpower + SVM | 42.82% | 9.03 pp |
| CSP + LDA | 60.30% | 15.74 pp |
| CSP + SVM | 60.22% | 17.42 pp |

The corresponding subject-level results and derived comparison are available in:

- `results/tables/classical_ml/within_session/subject_metrics_all_subjects.csv`
- `results/tables/classical_ml/within_session/group_summary_documented.csv`
- `results/tables/model_comparison/within_session_accuracy_by_subject.csv`

## Cross-session results

Mean ± sample SD across the nine subjects:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Bandpower + LDA | 52.43 ± 13.68% | 51.40 ± 13.79% |
| Bandpower + SVM | 43.67 ± 11.29% | 42.17 ± 11.07% |
| CSP + LDA | 57.95 ± 12.85% | 54.78 ± 14.72% |
| CSP + SVM | 56.87 ± 11.42% | 53.60 ± 13.00% |

These values are a different protocol and must not be mixed into the within-session five-model comparison.

## CSP interpretability

CSP spatial patterns are analysed separately from predictive performance. The Subject-1 visualisation fits CSP on the full selected `0train` data for descriptive inspection; this full-data fit is not used to calculate the LOGO results. The group-level analysis fits subject-specific CSP patterns on each subject's full `0train` data, then uses matching and sign alignment to compare patterns across subjects.

In the archived group-level outputs, the mean off-diagonal absolute pairwise topography correlation is approximately **0.700**. Subject 7 is the selected medoid. Group component 3 has the highest mean absolute correlation to the medoid across subjects (approximately **0.872**, calculated from `subject_component_alignment.csv`). These values describe similarity of sensor-level CSP patterns, not shared cortical sources or a neurophysiological mechanism.

## Methodological limits

- LOGO folds have overlapping training sets; six fold scores are not six independent samples.
- The between-subject SD is a descriptive measure, not a confidence interval.
- The project uses fixed baseline hyperparameters rather than an exhaustive nested search for every classical pipeline.
- The CSP group-pattern analysis is exploratory and separate from the classification performance evaluation.
- No cross-subject generalization experiment is included.
