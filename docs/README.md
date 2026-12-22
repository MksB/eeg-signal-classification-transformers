# EEG Motor-Imagery Classification: Classical ML vs. EEGNet

A reproducible, subject-specific EEG classification project comparing four classical machine-learning pipelines with a compact PyTorch implementation of EEGNet on **BCI Competition IV Dataset 2a (`BNCI2014_001`)**.

The repository follows the complete workflow: dataset exploration, preprocessing, classical baselines, CSP pattern analysis, EEGNet implementation and evaluation, result auditing, and documentation.

## Project at a glance

| Item | Project setup |
|---|---|
| Dataset | BNCI2014_001 / BCI Competition IV Dataset 2a |
| Participants | 9 subjects |
| Input | 22 EEG channels, 250 Hz |
| Classes | Left hand, right hand, feet, tongue |
| Epochs used for modelling | 0.5–3.5 s after cue; 751 samples |
| Preprocessing | Run-wise 8–30 Hz FIR zero-phase band-pass; no baseline correction |
| Classical evaluation | Within-session Leave-One-Run-Out (LOGO); additional 0train → 1test evaluation |
| EEGNet evaluation | Within-session outer LOGO with run-based inner validation; 5 seeds |

## Main within-session results

Mean accuracy is averaged equally across the nine subject-level results. The SD column is the **sample standard deviation between subjects**, in percentage points (pp).

| Model | Mean accuracy | SD between subjects |
|---|---:|---:|
| Bandpower + LDA | 53.55% | 11.84 pp |
| Bandpower + SVM | 42.82% | 9.03 pp |
| CSP + LDA | 60.30% | 15.74 pp |
| CSP + SVM | 60.22% | 17.42 pp |
| **EEGNet** | **70.33%** | **0.87 pp** |

The EEGNet group mean is 10.03 pp above the CSP + LDA reference in this specific within-session comparison. This is a **descriptive difference**, not a statistical significance result. EEGNet is higher than each CSP model for 5 of the 9 subjects, not for all subjects.

![Within-session classical ML vs. EEGNet](../results/figures/model_comparison/within_session_classical_vs_eegnet_accuracy.png)

> **Interpretation note:** EEGNet's between-subject SD of 0.87 pp is unusually narrow relative to the classical-model spreads in this project. The saved audit confirms internal consistency of the exported predictions, metrics, folds and checkpoints; it does not by itself rule out every possible issue in the historical data or training pipeline. This unusually small spread is therefore documented as a point requiring follow-up, not as evidence of uniformly reliable performance.

## Repository structure

The project files supplied in the separate notebook, Python-source and results archives fit into the following repository layout:

```text
project-root/
├── README.md
├── requirements.txt
├── docs/
│   ├── README.md
│   ├── DOCUMENTATION_MANIFEST.md
│   └── docs/
│       ├── project_overview.md
│       ├── dataset_and_preprocessing.md
│       ├── notebook_guide.md
│       ├── classical_ml.md
│       ├── eegnet.md
│       ├── results_and_comparison.md
│       ├── reproducibility_and_provenance.md
│       ├── limitations.md
│       ├── project_decisions.md
│       └── documentation_audit.md
├── notebooks/
│   └── *.ipynb
├── src/
│   └── workflow-stage folders
└── results/
    ├── README.md
    ├── docs/
    ├── figures/
    ├── tables/
    └── metadata/
```

The folder layout above is the recommended combined GitHub layout. The notebook, Python-source and results archives were supplied as separate deliverables and should be unpacked into their corresponding top-level folders.

## Start here

1. Read [Project overview](docs/project_overview.md) for the scope and workflow.
2. Read [Dataset and preprocessing](docs/dataset_and_preprocessing.md) before interpreting model inputs.
3. Use the [Notebook guide](docs/notebook_guide.md) to understand which notebook produced which stage and which notebook contains the final benchmark.
4. Review the [results and comparison](docs/results_and_comparison.md), then browse the detailed [figure catalog](../results/docs/FIGURE_CATALOG.md) and [table catalog](../results/docs/TABLE_CATALOG.md).
5. See [reproducibility and provenance](docs/reproducibility_and_provenance.md) before attempting to reproduce the archived results.

## Evaluation protocols — do not conflate them

- **Classical within-session:** six LOGO folds per subject in session `0train`; one run (48 trials) is held out per fold.
- **Classical cross-session:** train on `0train` and test on `1test`, separately for each subject.
- **EEGNet:** within-session only. Each of the six outer folds uses one remaining run for inner early stopping/epoch selection and then refits a fresh model on all five outer-training runs. No EEGNet cross-session result is available.

The final EEGNet run contains 9 subjects × 5 seeds × 6 outer folds = **270 outer-fold evaluations**. Each fold includes an inner model fit and a final refit, so the benchmark records **540 model-fitting runs** (270 inner fits + 270 final refits), **270 final checkpoints**, and **12,960 out-of-fold prediction rows**.

## Scope and limitations

This is an offline software and analysis project, not a clinical system or real-time BCI. The results describe one public dataset with nine subjects. The direct classical-versus-EEGNet comparison is limited to the within-session protocol. No cross-subject evaluation, EEGNet cross-session benchmark or statistical significance test is included. See [Limitations](docs/limitations.md).

## References

- Lawhern, V. J. et al. (2018). *EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces*. Journal of Neural Engineering, 15(5). https://doi.org/10.1088/1741-2552/aace8c
- BCI Competition IV, Dataset 2a: https://www.bbci.de/competition/iv/
- MOABB documentation: https://moabb.neurotechx.com/
- MNE-Python documentation: https://mne.tools/stable/
- PyTorch documentation: https://pytorch.org/docs/stable/
