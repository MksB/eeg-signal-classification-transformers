# Project overview

## Purpose

**EEG Motor-Imagery Classification: Classical ML vs. EEGNet** investigates four-class motor-imagery decoding from scalp EEG. It compares two families of approaches:

- classical pipelines that extract hand-designed spectral or spatial features (Bandpower and Common Spatial Patterns), followed by LDA or SVM;
- a compact convolutional neural network based on EEGNet, implemented in PyTorch, which learns temporal and spatial filters from the preprocessed epochs.

The goal is a transparent, well-structured software and analysis workflow. The project does not claim to introduce a new algorithm, establish clinical utility or provide a real-time brain-computer interface.

## Research question

Under the documented within-session run-wise evaluation on BNCI2014_001, how do four fixed classical pipelines compare with the project's EEGNet implementation? A separate cross-session analysis is available for the classical models only.

## Project stages

| Stage | Work | Primary notebook |
|---|---|---|
| 1 — Exploration | Inspect channels, events, run structure, class balance, descriptive statistics and PSD | `1_dataset_exploration.ipynb`; `1.2_statistical_descriptive_analysis_subject_1.ipynb` |
| 2 — Preprocessing | Filter each run, epoch the four classes, preserve run/trial metadata and save MNE Epochs | `2_preprocessing.ipynb` |
| 3 — Classical ML | Compare Bandpower/CSP with LDA/RBF-SVM; run within-session and cross-session evaluation; inspect CSP patterns | `3_classical_machine_learning_baselines.ipynb` |
| 4 — EEGNet implementation | Define the model, tensor adapter, training utilities and technical tests | `4_eegnet_pytorch.ipynb` |
| 4.1 — Integration check | Run a real-data smoke test on Subject 1; verify data loading and model training | `4.1_real_smoke_test.ipynb` |
| 4.2 — Final EEGNet benchmark | Run the nine-subject, five-seed, outer-LOGO benchmark with run-based inner validation and audit the outputs | `4.2_eegnet_logo_benchmark.ipynb` |

For details on notebook roles, see [Notebook guide](notebook_guide.md).

## Dataset and task

The project uses BNCI2014_001, also known as BCI Competition IV Dataset 2a, accessed through MOABB. It contains nine subjects, 22 EEG channels, a 250 Hz sampling rate, and four motor-imagery classes: `left_hand`, `right_hand`, `feet` and `tongue`. Each session contains six runs of 48 trials (288 trials in total per subject/session).

The model input is filtered from 8 to 30 Hz and epoched from 0.5 to 3.5 seconds after the cue, yielding 751 samples per channel. The initial exploration notebook uses a different, explicitly exploratory epoch window; it is not the source of the model input epochs. See [Dataset and preprocessing](dataset_and_preprocessing.md).

## Compared approaches

### Classical ML

- Bandpower + LDA
- Bandpower + RBF-SVM
- CSP + LDA
- CSP + RBF-SVM

Feature scaling and the data-fitted CSP transformation are part of scikit-learn pipelines and are fitted within each training fold. Classical model configurations are fixed project baselines rather than the result of an exhaustive hyperparameter search.

### EEGNet

The final benchmark uses the project's EEGNet-8,2-style PyTorch implementation with 3,420 trainable parameters. Its input tensor shape is `(batch, 1, 22, 751)`. The model is trained with Adam and cross-entropy loss, with early stopping based on a run held out from the outer training partition.

## Evaluation boundaries

The three performance protocols are distinct:

1. **Classical within-session:** outer Leave-One-Run-Out evaluation in `0train`.
2. **Classical cross-session:** fit on `0train`, evaluate on `1test`.
3. **EEGNet within-session:** outer Leave-One-Run-Out evaluation in `0train`, with a run-based inner validation procedure for epoch selection and a fresh outer-fold refit.

Only protocol 1 supports the direct five-model comparison. EEGNet was not evaluated cross-session or cross-subject. The project does not include an inferential significance test.

## Headline outcome

The EEGNet within-session group mean is 70.33% accuracy (sample SD 0.87 percentage points across the nine subject means after averaging five seeds within each subject). The best classical group mean is CSP + LDA at 60.30% (SD 15.74 pp). The difference is descriptive and is not consistent for every subject: EEGNet has higher accuracy than either CSP model in five of nine subject-level comparisons.

The unusually small EEGNet between-subject spread is explicitly treated as an audit/interpretation caveat. The independent audit establishes internal consistency of the exported result files; it is not a proof that every possible source of leakage or data-pipeline error is absent.

## Final project scope

The completed scope ends at milestone 4. EEGConformer/Transformer, cross-subject generalization, EEGNet cross-session evaluation, a real-time demonstrator and extensive hyperparameter optimization were not implemented. See [Project decisions](project_decisions.md) and [Limitations](limitations.md).
