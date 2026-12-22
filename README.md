# EEG Motor Imagery Classification: Classical Machine Learning vs. EEGNet

*An empirical comparison of classical machine learning approaches and EEGNet using within-subject, leave-one-run-out cross-validation.*

**Scope and limitations:** The findings are specific to the dataset and evaluation protocols used in this study. Cross-subject generalization and real-time BCI performance were not evaluated. Cross-session evaluation was conducted for classical models only, not EEGNet.

**Can a compact neural network learn useful EEG representations better than hand-crafted features?**  
This project explores that question by comparing four classical machine-learning pipelines with **EEGNet**, a compact convolutional neural network, on a four-class motor-imagery task.

The repository documents the full workflow—from dataset exploration and EEG preprocessing to model training, subject-wise evaluation, result auditing, and interpretation. The aim is a transparent, practical comparison, not a claim that deep learning is universally superior.

<p align="center">
  <img src="results/figures/model_comparison/within_session_classical_vs_eegnet_accuracy.png" alt="Within-session accuracy comparison between classical machine-learning models and EEGNet" width="850" />
</p>

## At a glance

| | Project setup |
|---|---|
| **Dataset** | BNCI2014_001 — BCI Competition IV, Dataset 2a |
| **Participants** | 9 subjects |
| **EEG input** | 22 channels, sampled at 250 Hz |
| **Motor-imagery classes** | Left hand, right hand, feet, tongue (4 balanced classes; 25% nominal chance level) |
| **Model input window** | 0.5–3.5 s after the cue (751 samples) |
| **Signal preprocessing** | 8–30 Hz band-pass filtering; no baseline correction |
| **Classical evaluation** | Within-session Leave-One-Run-Out (LOGO), plus a separate 0train → 1test cross-session evaluation |
| **EEGNet evaluation** | Within-session outer LOGO, run-based inner validation, 5 random seeds |
| **Implementation** | Python, MNE-Python, MOABB, scikit-learn, PyTorch |
| **Project artifacts** | 7 Colab notebooks, 17 standalone Python scripts, 33 curated figures, 91 CSV result tables |

## The main finding

In the **within-session `0train` comparison**, EEGNet achieved the highest group-mean accuracy among the five evaluated pipelines. The values below are means across the nine subject-level results; the SD is the **sample standard deviation between subjects**, in percentage points (pp).

| Model | Mean accuracy | SD between subjects |
|---|---:|---:|
| Bandpower + LDA | 53.55% | 11.84 pp |
| Bandpower + SVM | 42.82% | 9.03 pp |
| CSP + LDA | 60.30% | 15.74 pp |
| CSP + SVM | 60.22% | 17.42 pp |
| **EEGNet** | **70.33%** | **0.87 pp** |

The EEGNet group mean is **10.03 pp above CSP + LDA** and **10.11 pp above CSP + SVM** in this particular comparison. However, EEGNet has higher accuracy than the CSP models on only **5 of the 9 subjects**. These are descriptive differences: the project does not report a paired significance test or subject-level bootstrap confidence intervals.

> **A result worth investigating:** EEGNet's between-subject SD (0.87 pp) is unusually narrow compared with the classical-model spreads. The saved audit checks the consistency of exported predictions, folds, metrics, and checkpoints, but it cannot rule out every possible issue in the historical data or training pipeline. The narrow spread is therefore treated as an observation requiring follow-up—not as proof of uniformly reliable performance.

## What the models are comparing

### Classical machine learning

The project evaluates four combinations of feature extraction and classification:

1. **Bandpower + LDA** — Welch-based spectral power features followed by Linear Discriminant Analysis.
2. **Bandpower + SVM** — the same bandpower features followed by an RBF-kernel Support Vector Machine.
3. **CSP + LDA** — Common Spatial Patterns for spatial feature extraction, followed by LDA.
4. **CSP + SVM** — Common Spatial Patterns followed by an RBF-kernel SVM.

The bandpower features are computed from the 8–13 Hz and 13–30 Hz ranges. CSP fitting and feature standardization are performed within the relevant training folds. The classical SVM pipeline uses balanced class weights.

### EEGNet

EEGNet is implemented in PyTorch. Its compact architecture combines temporal convolutions, depthwise spatial convolutions across EEG channels, and separable convolutions before a four-class classification head. The project configuration follows an EEGNet-8,2-style setup (F1 = 8, depth multiplier = 2, F2 = 16).

The implemented network has approximately 3,420 trainable parameters. Unlike the classical pipelines, EEGNet learns its spatial and temporal representations directly from the preprocessed EEG epochs. It still receives signals filtered to 8–30 Hz; it is not trained on unfiltered raw EEG.

## Evaluation design

### Within-session comparison (`0train`)

The primary five-model comparison uses **Leave-One-Run-Out (LOGO)** evaluation separately for each subject. Each subject has six runs, with 48 trials per run:

- 1 run (48 trials) is held out for the outer test fold.
- The remaining 5 runs (240 trials) form the outer training data.
- The process is repeated for all 6 runs, giving each trial one out-of-fold (OOF) prediction per model run/seed.

For EEGNet, a run-based inner validation step uses four runs (192 trials) for training and one run (48 trials) for validation to select the training duration. A newly initialized model is then refitted on all five outer-training runs (240 trials) before prediction on the untouched outer test run. The benchmark uses 5 fixed seeds (2026–2030).

| EEGNet benchmark quantity | Count |
|---|---:|
| Subjects × seeds × outer folds | 9 × 5 × 6 = **270 outer-fold evaluations** |
| Inner training fits | 270 |
| Final refit fits | 270 |
| Total fit executions | **540** |
| Final checkpoints | 270 |
| Exported OOF prediction rows | 12,960 |

The 12,960 prediction rows include repeated predictions for the same underlying trials across five seeds. They are **not 12,960 independent EEG epochs**. Likewise, seeds are repeated model initializations, not additional participants.

### Cross-session evaluation

The four classical models were also trained on `0train` and evaluated on the separate `1test` session. This is a different evaluation protocol and is reported separately:

| Classical model | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) |
|---|---:|---:|
| Bandpower + LDA | 52.43 ± 13.68% | 51.40 ± 13.79% |
| Bandpower + SVM | 43.67 ± 11.29% | 42.17 ± 11.07% |
| CSP + LDA | 57.95 ± 12.85% | 54.78 ± 14.72% |
| CSP + SVM | 56.87 ± 11.42% | 53.60 ± 13.00% |

**EEGNet was not evaluated on the `0train` → `1test` cross-session protocol.** No cross-session EEGNet comparison or superiority claim is supported by the archived experiments.

## Beyond overall accuracy

Overall accuracy does not show which motor-imagery classes are easier or harder to recognize. The pooled EEGNet class-level results are:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Left hand | 80.91% | 62.78% | 70.70% |
| Right hand | 68.69% | 90.31% | 78.03% |
| Feet | 61.27% | 50.43% | 55.32% |
| Tongue | 71.64% | 77.81% | 74.60% |

The `feet` class has the lowest recall (50.43%), while `right hand` has the highest (90.31%). The pooled confusion matrix combines predictions across subjects and five seeds, so it is a descriptive view of error patterns rather than a collection of independent observations.

<p align="center">
  <img src="results/figures/eegnet/evaluation/pooled_confusion_matrix.png" alt="Pooled EEGNet confusion matrix for the four motor-imagery classes" width="680" />
</p>

## Looking inside the classical models: CSP patterns

In addition to classification scores, the project explores the spatial patterns learned by Common Spatial Patterns (CSP). Components are matched and sign-aligned across subjects before group-level summaries are calculated. Subject 7 is the selected medoid; group component 3 has the highest average absolute correlation to the medoid (approximately 0.872).

<p align="center">
  <img src="results/figures/csp_interpretability/group_level/group_mean_csp_topomaps.png" alt="Group-mean CSP sensor-space topographies" width="760" />
</p>

These visualizations are **sensor-space spatial patterns**, not anatomical source reconstructions or proof of shared neural mechanisms. The group analysis is exploratory and is kept separate from model-performance estimates.

## Repository map

The uploaded repository contains the notebooks, standalone Python programs, results, and documentation in this layout:

```text
EEG_Motor_Imagery_Classification/
├── README.md
├── requirements.txt
├── data/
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
│   ├── README.md
│   └── *.ipynb
├── results/
│   ├── README.md
│   ├── docs/
│   ├── figures/
│   ├── tables/
│   └── metadata/
└── src/
    ├── README.md
    ├── PROJECT_README.md
    ├── requirements.txt
    ├── 01_exploration/
    ├── 02_preprocessing/
    ├── 03_classical_ml/
    └── 04_eegnet/
```

The tree reflects the folders and documentation locations present in this repository. Paths in the links above are relative to the repository root.

## Getting started

### 1. Environment

The standalone scripts are intended for Python 3.10 or later. From the repository root, create and activate a virtual environment:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU execution, install a PyTorch build compatible with the target machine's CUDA runtime. The correct PyTorch installation command depends on the platform and CUDA version.

### 2. Explore and preprocess

The notebooks provide a guided, step-by-step workflow. The standalone scripts provide command-line entry points for the same project stages. For example, to preprocess Subject 1's `0train` session:

```bash
python src/02_preprocessing/preprocessing.py \
    --subject 1 \
    --session 0train \
    --output-dir data/processed
```

### 3. Continue with the model workflows

Use the [notebook guide](docs/docs/notebook_guide.md) for the intended workflow. The standalone programs are organized under `src/`; use each script’s `--help` option for its command-line arguments. The full EEGNet benchmark expects preprocessed epoch files for all nine subjects and a compatible CUDA environment; it does not silently fall back to CPU.

## Documentation and results

- **[Project overview](docs/docs/project_overview.md)** — goals, scope, and workflow.
- **[Dataset and preprocessing](docs/docs/dataset_and_preprocessing.md)** — data, channels, epoching, and filter settings.
- **[Notebook guide](docs/docs/notebook_guide.md)** — what each of the seven notebooks does and how they fit together.
- **[Classical ML](docs/docs/classical_ml.md)** — feature extraction, CSP, classifiers, and evaluation.
- **[EEGNet](docs/docs/eegnet.md)** — architecture, training procedure, validation, and benchmark.
- **[Results and comparison](docs/docs/results_and_comparison.md)** — detailed metrics and interpretation.
- **[Reproducibility and provenance](docs/docs/reproducibility_and_provenance.md)** — archived configurations, audit scope, and provenance gaps.
- **[Limitations](docs/docs/limitations.md)** — what can and cannot be concluded.
- **[Results overview](results/README.md)** — figures, tables, and result metadata.
- **[Figure catalog](results/docs/FIGURE_CATALOG.md)** and **[table catalog](results/docs/TABLE_CATALOG.md)** — detailed artifact references.

## Scope, limitations, and reproducibility

This is an **offline EEG analysis and software project**. It is not a real-time brain-computer interface, a clinical system, or a medical diagnostic tool.

The main limitations are:

- The evaluation uses one public dataset with nine subjects and four motor-imagery classes.
- The direct five-model comparison is within-session only. Cross-session results are available for the classical models, but not for EEGNet.
- No cross-subject generalization experiment or statistical significance test is included.
- The 70% accuracy reference used in some plots is a project-specific target, not a universal performance standard.
- CSP topographies are sensor-space patterns and should not be interpreted as cortical source maps.
- The archived EEGNet audit checks exported prediction keys, fold counts, metrics, and checkpoint loading. It does not establish that every historical stage of the data pipeline is free from possible optimism or leakage.
- Preprocessing sidecar paths and hashes are missing for the nine subjects in the supplied result archive, and raw FIF files are not included. Exact bit-for-bit reproduction of the historical benchmark is therefore not guaranteed from the archives alone.

The notebooks and extracted Python scripts were cleaned and checked for structural or syntax issues during project packaging. **The complete MOABB preprocessing workflow, all classical benchmarks, and the 270-fold CUDA EEGNet benchmark were not rerun as part of that packaging.** Treat the archived metrics as the documented outputs of the supplied experiments, not as results freshly reproduced by the packaging step.

## Project scope decisions

The final project covers dataset exploration, preprocessing, classical ML baselines, CSP interpretability, EEGNet implementation, within-session evaluation, and result auditing. An EEGConformer or custom Transformer extension was considered but intentionally left outside the final scope so that the completed work could focus on a coherent and documented comparison.

## References

- Lawhern, V. J. et al. (2018). [EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces](https://doi.org/10.1088/1741-2552/aace8c). *Journal of Neural Engineering*, 15(5).
- [BCI Competition IV — Dataset 2a](https://www.bbci.de/competition/iv/).
- [MOABB documentation](https://moabb.neurotechx.com/).
- [MNE-Python documentation](https://mne.tools/stable/).
- [scikit-learn documentation](https://scikit-learn.org/stable/).
- [PyTorch documentation](https://pytorch.org/docs/stable/).

---

*For detailed experimental definitions and the full set of archived figures and tables, start with [`docs/docs/results_and_comparison.md`](docs/docs/results_and_comparison.md) and [`results/README.md`](results/README.md).*
