# EEG Motor-Imagery Classification: Classical ML vs. EEGNet

**An end-to-end, leakage-aware benchmark on BCI Competition IV 2a (BNCI2014_001): 9 subjects, 22 EEG channels, 4 mental-task classes.**
Raw signals → preprocessing → interpretable classical baselines → a deep-learning model, evaluated with nested cross-validation, 5 random seeds and an independent audit of the results.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EEGNet-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn&logoColor=white)
![MNE](https://img.shields.io/badge/MNE--Python-EEG-1f77b4)

---

## TL;DR for a quick read

| | |
|---|---|
| **Question** | Can imagined movement (left hand, right hand, feet, tongue) be decoded from 22-channel EEG, and does a small deep network beat well-tuned classical methods? |
| **Data** | 9 subjects × 2 sessions, 288 trials per session, 4 balanced classes (chance level = **25 %**) |
| **Best classical model** | CSP + LDA: **60.3 %** within-session accuracy (SD between subjects 15.7 pp) |
| **EEGNet (PyTorch)** | **70.3 %** within-session accuracy, about **+10 pp** over CSP + LDA (descriptive comparison, no significance test) |
| **Rigor** | Nested run-wise validation, 45 subject × seed groups, 12,960 out-of-fold predictions, 270 trained models, automated audit of metrics and fold structure |
| **Stack** | Python · NumPy · pandas · MNE · MOABB · scikit-learn · PyTorch (CUDA) · Matplotlib · Jupyter |

![Within-session accuracy: classical models vs. EEGNet](../results/figures/model_comparison/within_session_classical_vs_eegnet_accuracy.png)

*Bars: mean over 9 subjects. Error bars: sample SD between subjects. Dots: individual subjects (EEGNet: mean of 5 seeds). Dashed line: 70 % project reference. A small number of legacy figure labels may remain in German; notebook documentation and code comments are in English.*

---

## Why this project

EEG is noisy, high-dimensional and strongly person-specific, which makes it a good test of whether an analysis is actually sound. Small mistakes, such as fitting a scaler on all data or mixing trials from the same recording run across train and test, quietly inflate accuracy. This project is built to avoid those mistakes and to report results with their uncertainty.

What it demonstrates:

- **Structured analytical workflow:** exploration → preprocessing → baselines → modeling → interpretation → audit, one numbered stage after another.
- **Leakage-conscious evaluation:** every fitted transformation lives inside a scikit-learn `Pipeline`, and splits follow the recording-run structure of the data.
- **Statistical honesty:** between-subject variance and seed variance are reported separately, a pooled metric is never presented as independent data, and claims are limited to what was actually evaluated.
- **Reproducibility:** fixed seeds, deterministic PyTorch settings, preprocessing provenance, configuration and package manifests, and checkpoint verification.
- **Communication:** figures and summary tables for every stage, and documented limitations instead of hidden ones.

---

## The data

[BCI Competition IV Dataset 2a](https://www.bbci.de/competition/iv/), loaded through [MOABB](https://moabb.neurotechx.com/) as `BNCI2014_001`.

- 9 subjects, 22 EEG channels, 250 Hz sampling rate
- 4 motor-imagery classes: `left_hand`, `right_hand`, `feet`, `tongue`
- Session `0train`: 6 runs × 48 trials = 288 trials per subject (perfectly class-balanced); session `1test`: 288 further trials recorded on a different day

---

## Pipeline

```
 Raw EEG (MOABB)
      │
      ▼
 01  Dataset exploration ──── channels, events, class balance, per-channel statistics, PSD
      │
      ▼
 02  Preprocessing ───────── 8–30 Hz band-pass · epochs 0.5–3.5 s after cue (751 samples)
      │                      no baseline correction · run/subject/session metadata kept
      ▼
 03  Classical baselines ─── Bandpower + {LDA, SVM}  ·  CSP + {LDA, SVM}
      │                      Leave-One-Run-Out (within-session) + cross-session test
      ▼
 04  EEGNet (PyTorch) ───── nested run-wise validation, early stopping, 5 seeds
      │
      ▼
 Audit & provenance ─────── metric re-computation, fold checks, checkpoint verification
```

| Stage | What was done |
|---|---|
| **01 Exploration** | Dataset structure, class balance, per-channel mean / SD / peak-to-peak amplitude and power spectral density (Subject 1 deep-dive). |
| **02 Preprocessing** | Each run loaded separately, 8–30 Hz band-pass (covers the mu and beta rhythms relevant for motor imagery), cue-locked epochs, annotation-based rejection, QC reports and provenance saved per subject. |
| **03 Classical ML** | **Features:** log band power in 8–13 Hz and 13–30 Hz per channel, or 4-component Common Spatial Patterns (CSP). **Classifiers:** shrinkage-LDA and RBF-SVM. Scaling and CSP are fitted on training folds only. |
| **04 EEGNet** | Compact EEGNet-8,2-style CNN, **3,420 trainable parameters** (temporal conv → depthwise spatial conv → separable conv → linear), with max-norm constraints, Adam, gradient clipping and early stopping on a held-out validation run. |

---

## Notebook guide

The notebooks follow the numbered project workflow:

| Notebook | Purpose |
|---|---|
| `../notebooks/1_dataset_exploration.ipynb` | Initial inspection of one explicitly selected recording, its channels, events, epochs and PSD. |
| `../notebooks/1.2_statistical_descriptive_analysis_subject_1.ipynb` | Channel-wise descriptive statistics and spectral analysis for Subject 1. |
| `../notebooks/2_preprocessing.ipynb` | Reproducible run-wise filtering, epoching, metadata retention and preprocessing provenance. |
| `../notebooks/3_classical_machine_learning_baselines.ipynb` | Band-power/CSP baselines, CSP interpretability, within-session LOGO and cross-session evaluation. |
| `../notebooks/4_eegnet_pytorch.ipynb` | EEGNet architecture, tensor conversion, training utilities and technical validation. |
| `../notebooks/4.1_real_smoke_test.ipynb` | Real-data integration smoke test with a reserved run; diagnostic only. |
| `../notebooks/4.2_eegnet_logo_benchmark.ipynb` | Full nine-subject EEGNet nested run-wise LOGO benchmark and independent result audit. It can optionally combine EEGNet results with the classical reference CSV exported by notebook 3. |

The `4_eegnet_pytorch` and `4.1` notebooks are implementation and integration stages. The main EEGNet performance results are produced by `4.2`.

---

## Evaluation design

Small EEG datasets are easy to over-read, so the protocol is conservative.

- **Within-session:** Leave-One-Run-Out (LORO) inside each subject, 6 folds per subject. Trials from one recording run never appear in both train and test.
- **Nested validation (EEGNet):** inside every outer fold, one run is held out from the training runs for early stopping and epoch selection (192 train / 48 validation trials). The outer test run (48 trials) is never touched. The model is then refit on 240 trials for the selected number of epochs.
- **Cross-session (classical models):** train on `0train`, test on `1test`.
- **Seeds:** EEGNet is trained with 5 initializations (2026–2030), 270 models in total.
- **Aggregation, done in the right order:** metrics per subject and seed → mean over seeds within subject → equal-weighted mean and sample SD over the 9 subjects. Subjects are the unit of analysis. Seeds are repeats, not independent samples.

---

# Results

## 1. Within-session accuracy (Leave-One-Run-Out)

Mean ± SD between the 9 subjects. Chance level is 25 %.

| Model | Accuracy | Notes |
|---|---:|---|
| Bandpower + SVM | 42.8 % ± 9.0 | |
| Bandpower + LDA | 53.6 % ± 11.8 | |
| CSP + SVM | 60.2 % ± 17.4 | |
| CSP + LDA | 60.3 % ± 15.7 | best classical model |
| **EEGNet** | **70.3 % ± 0.9** | macro-F1 69.6 % · 5 seeds per subject |

### Accuracy for every subject (%)

| Subject | Bandpower + LDA | Bandpower + SVM | CSP + LDA | CSP + SVM | **EEGNet** |
|:-:|---:|---:|---:|---:|---:|
| 1 | 61.8 | 51.0 | 76.4 | **78.5** | 70.1 |
| 2 | 46.2 | 34.0 | 51.4 | 51.4 | **69.7** |
| 3 | 64.9 | 54.2 | 74.3 | **76.4** | 70.2 |
| 4 | 45.5 | 40.3 | 45.5 | 45.1 | **69.7** |
| 5 | 34.4 | 29.9 | 37.5 | 35.8 | **70.4** |
| 6 | 40.6 | 34.7 | 44.1 | 38.9 | **70.1** |
| 7 | 62.5 | 41.0 | 73.6 | 73.6 | **70.1** |
| 8 | 65.3 | 46.5 | **76.4** | **76.4** | 72.6 |
| 9 | 60.8 | 53.8 | 63.5 | 66.0 | **70.1** |
| **Mean** | 53.6 | 42.8 | 60.3 | 60.2 | **70.3** |

Best model per subject in bold. EEGNet values are the mean over 5 seeds.

![Within-subject accuracy by subject and model](../results/figures/classical_ml/within_session/group/subject_accuracy_by_model.png)

*The classical models rise and fall together: subjects 1, 3, 7 and 8 are easy, while subjects 4, 5 and 6 stay close to 35–45 %. This is the usual "BCI illiteracy" pattern, where some people simply produce weaker motor-imagery signals.*

### Paired comparison per subject (EEGNet minus classical, in percentage points)

| Comparison | Mean difference | EEGNet higher in |
|---|---:|---:|
| vs. Bandpower + SVM | +27.5 | 9 / 9 subjects |
| vs. Bandpower + LDA | +16.8 | 9 / 9 subjects |
| vs. CSP + SVM | +10.1 | 5 / 9 subjects |
| vs. CSP + LDA | +10.0 | 5 / 9 subjects |

**Reading this fairly:** EEGNet clearly beats band-power features for every subject. Against CSP it wins on average but not for every person. For subjects 1, 3, 7 and 8, CSP + LDA reaches 73.6–76.4 % and EEGNet does not beat it. This is a descriptive comparison over 9 subjects, not a significance test.

---

## 2. How stable is EEGNet? Seeds, folds and runs

![EEGNet accuracy per subject and training seed](../results/figures/eegnet/evaluation/subject_accuracy_by_seed.png)

*Each line is one random seed. Note the zoomed y-axis (65–76 %).*

| Source of variability | Value |
|---|---|
| Between-subject SD of the subject means | 0.9 pp (range 69.7–72.6 %) |
| Seed-to-seed SD inside a subject (mean over subjects) | 1.95 pp (range 1.05–3.42 pp) |
| SD of the five seed-level group means | 0.56 pp |
| Single-fold accuracy (270 folds of 48 trials) | mean 70.3 %, SD 7.2 pp, range 54.2–87.5 % |
| Accuracy by held-out run | 61.6 % (run 4) up to 76.9 % (run 3) |

Single folds fluctuate by several points, so differences of 1–2 pp between subjects or seeds are within noise.

### Training behavior

<p align="center">
  <img src="../results/figures/eegnet/training/m4_2_mean_inner_validation_loss_by_epoch.png" width="48%" alt="Mean inner validation loss by epoch">
  <img src="../results/figures/eegnet/training/m4_1_preliminary_training_curves.png" width="48%" alt="Training and validation loss in the smoke test">
</p>

*Left: mean inner-validation loss over all 270 models, still slowly falling at the 300-epoch cap. Right: training vs. validation loss in the early smoke test (three seeds).*

The selected number of epochs averaged 145 (range 37–299). In 10 of 270 folds training reached the 300-epoch limit, so a longer budget could help a few folds.

---

## 3. Where do the models make mistakes?

### EEGNet (pooled over 9 subjects × 5 seeds)

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| right_hand | 68.7 % | 90.3 % | 78.0 % |
| tongue | 71.6 % | 77.8 % | 74.6 % |
| left_hand | 80.9 % | 62.8 % | 70.7 % |
| feet | 61.3 % | 50.4 % | 55.3 % |

<p align="center">
  <img src="../results/figures/eegnet/evaluation/pooled_confusion_matrix.png" width="55%" alt="Row-normalized pooled EEGNet confusion matrix">
</p>

Two error families stand out:

- **Left ↔ right hand:** 30.8 % of left-hand trials are predicted as right hand, while right hand is recognized best (90.3 %). The model leans toward "right hand".
- **Feet ↔ tongue:** 30.0 % of foot trials are predicted as tongue and 21.7 % of tongue trials as feet. `feet` is the hardest class (50.4 % recall). A plausible neurophysiological reason is that foot and tongue areas lie close together near the midline and are hard to separate from scalp EEG. This is a hypothesis, not something this project tested.

Hand classes are almost never confused with tongue (0.0–0.8 %).

The pooled matrix aggregates 5 seeds over the same trials, so it describes error patterns and is not 12,960 independent samples.

### Classical models

<p align="center">
  <img src="../results/figures/classical_ml/within_session/per_subject/subject_01_confusion_matrices.png" width="95%" alt="Confusion matrices of the four classical models for Subject 1">
</p>

*Within-session confusion matrices of the four classical models for Subject 1. Matrices for every subject are in `../results/figures/classical_ml/within_session/per_subject/`.*

---

## 4. Within-session vs. cross-session (classical models)

Train on session `0train`, test on the later session `1test`.

| Model | Within-session | Cross-session | Difference |
|---|---:|---:|---:|
| Bandpower + SVM | 42.8 ± 9.0 % | 43.7 ± 11.3 % | +0.8 pp |
| Bandpower + LDA | 53.6 ± 11.8 % | 52.4 ± 13.7 % | −1.1 pp |
| CSP + SVM | 60.2 ± 17.4 % | 56.9 ± 11.4 % | −3.4 pp |
| CSP + LDA | 60.3 ± 15.7 % | 57.9 ± 12.9 % | −2.4 pp |

Cross-session macro-F1: Bandpower + SVM 42.2 %, Bandpower + LDA 51.4 %, CSP + SVM 53.6 %, CSP + LDA 54.8 %.

![Within-session vs. cross-session accuracy](../results/figures/classical_ml/cross_session/within_vs_cross_session_accuracy.png)

*Bars: mean ± SD over 9 subjects. Symbols: individual subjects. Dashed line: 25 % chance.*

Accuracy drops by only 2–3 points for the CSP models when tested on a new day, which suggests the learned spatial filters transfer reasonably across sessions. EEGNet was **not** evaluated cross-session, so no claim is made about it.

<p align="center">
  <img src="../results/figures/classical_ml/cross_session/cross_session_confusion_matrices.png" width="95%" alt="Cross-session confusion matrices of the classical models">
</p>

---

## 5. Interpretability: what do the CSP filters look like?

CSP spatial patterns were computed for every subject, aligned across subjects and normalized per subject.

![Group-mean CSP topographies](../results/figures/csp_interpretability/group_level/group_mean_csp_topomaps.png)

Components 1 and 2 show mirrored, **lateralized patterns over the left and right central (sensorimotor) cortex**, which matches the expected contralateral mu/beta signature of left- vs. right-hand imagery. Components 3 and 4 are broader, with frontal-to-parietal gradients.

<p align="center">
  <img src="../results/figures/csp_interpretability/group_level/all_subjects_aligned_csp_topomaps.png" width="48%" alt="Aligned CSP topographies of all subjects">
  <img src="../results/figures/csp_interpretability/group_level/group_sd_csp_topomaps.png" width="48%" alt="Between-subject SD of CSP topographies">
</p>

*Left: aligned CSP topographies of all nine subjects. Right: between-subject standard deviation of the patterns, showing where subjects disagree most.*

<p align="center">
  <img src="../results/figures/csp_interpretability/group_level/pairwise_csp_topography_similarity.png" width="48%" alt="Pairwise similarity of CSP topographies between subjects">
  <img src="../results/figures/csp_interpretability/subject_level/subject_01/csp_patterns_first_run.png" width="48%" alt="CSP patterns of Subject 1">
</p>

*Left: pairwise similarity of CSP topographies between subjects. Right: CSP patterns of Subject 1, the deep-dive subject.*

Per subject, the average matched correlation with the other subjects' patterns ranges from 0.58 (Subject 2) to 0.76 (Subject 7, the group medoid). The patterns are similar enough to share a common structure, but different enough to explain why a single model rarely transfers between people. Per-subject patterns are in `../results/figures/csp_interpretability/subject_level/subject_XX/csp_patterns_raw.png`, and class-wise component power for Subject 1 is in `../results/figures/csp_interpretability/subject_level/subject_01/component_power_by_class.png`.

---

## Quality assurance and audit

The EEGNet benchmark was audited independently of the training code (`../results/metadata/audit/`):

- 12,960 out-of-fold predictions = 9 subjects × 5 seeds × 288 trials, **0 duplicate rows**
- All 45 subject/seed groups have identical size and balanced class support
- Re-computed accuracy, balanced accuracy and macro-F1 match the exported tables (max difference ≈ 1e-16)
- 270 folds consistent with training histories, **0 consistency errors**; the refit epoch equals the selected epoch in every fold
- 270 / 270 checkpoints load successfully with finite weights
- Probabilities are finite and sum to 1 (max error ≈ 1e-7)

---

## Limitations and open points

Stated openly, because they matter when interpreting the numbers:

1. **EEGNet's between-subject spread is unusually small** (SD 0.9 pp, all nine subjects between 69.7 % and 72.6 %), whereas every classical model varies by 9–17 pp, and public EEGNet results on this dataset typically vary widely between subjects. Even Subject 5, who stays near 35–37 % with classical methods, reaches 70.4 %. Individual folds do vary normally (SD 7.2 pp), so the pattern appears only after averaging. It deserves a dedicated follow-up (for example a shuffled-label control, a majority-class sanity check and an inspection of the data pipeline) before the 70.3 % figure is treated as final. The audit confirms that the metrics are computed correctly from the predictions, not that the training protocol rules out every source of optimism.
2. **No EEGNet cross-session evaluation.** Cross-session numbers exist for the classical models only.
3. **Only 9 subjects.** Differences between models are descriptive. A paired test or bootstrap over subjects would be the next step.
4. **The 70 % threshold** is a project-specific target, not a general quality standard. The EEGNet mean exceeds it by only 0.33 pp, and 2 of 9 subjects are slightly below it.
5. **Training budget:** validation loss is still falling at the 300-epoch cap, and 10 of 270 folds hit that cap.
6. **Provenance gaps:** the archived EEGNet run has no preprocessing-sidecar hashes, and the exact runtime script of the historical run is reconstructed from evidence, not dumped verbatim (documented in `../results/metadata/configuration/`).
7. **Fixed hyper-parameters:** preprocessing (8–30 Hz, 0.5–3.5 s) and EEGNet settings were not tuned or ablated.

---

## Repository structure

The standalone Python-source archive is organized by workflow stage. The individual
scripts and their execution order are documented in the root `../README.md`.

```text
src/
├── 01_exploration/
│   ├── dataset_exploration.py
│   └── descriptive_statistics_subject_1.py
├── 02_preprocessing/
│   └── preprocessing.py
├── 03_classical_ml/
│   ├── milestone3_classical_baselines.py
│   ├── milestone3_1_csp_subject_comparison.py
│   ├── milestone3_1_2_csp_group_interpretability.py
│   ├── milestone3_final_evaluation.py
│   └── export_classical_reference_table.py
└── 04_eegnet/
    ├── model_training/
    │   ├── eegnet.py
    │   ├── eegnet_data.py
    │   ├── eegnet_training.py
    │   ├── validate_eegnet.py
    │   ├── real_data_smoke_test.py
    │   └── eegnet_grouped_training_demo.py
    └── benchmark/
        ├── eegnet.py
        ├── audit_m42_results.py
        └── milestone4_2_eegnet_logo_cuda.py
```

This source archive does not include the Jupyter notebooks, preprocessed EEG data,
or generated figures and result tables. Those remain separate project artifacts.

---

## Run it yourself

From the archive root, install the dependencies listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Preprocess the training session for each subject (1–9):

```bash
python src/02_preprocessing/preprocessing.py \
    --subject 1 --session 0train --output-dir data/processed
```

Repeat the command for subjects 2–9. For cross-session classical evaluation, also
preprocess session `1test` for all nine subjects.

Run the Subject-1 classical baseline:

```bash
python src/03_classical_ml/milestone3_classical_baselines.py \
    --epochs-file data/processed/sub-01_ses-0train_epo.fif \
    --output-dir results/classical/sub-01_ses-0train \
    --n-csp-components 4
```

Run the within-session subject benchmark and then export the table used for the
optional EEGNet comparison:

```bash
python src/03_classical_ml/milestone3_1_csp_subject_comparison.py \
    --mode subject-benchmark \
    --epochs-dir data/processed \
    --output-dir results/milestone3_1

python src/03_classical_ml/export_classical_reference_table.py
```

Run the EEGNet LOGO benchmark (CUDA is required; there is no silent CPU fallback):

```bash
python src/04_eegnet/benchmark/milestone4_2_eegnet_logo_cuda.py \
    --epochs-dir data/processed \
    --output-dir results/milestone4_2_benchmark \
    --subjects 1,2,3,4,5,6,7,8,9 \
    --seeds 2026,2027,2028,2029,2030 \
    --device cuda
```

For the remaining workflow stages, including CSP interpretability, cross-session
evaluation, EEGNet technical validation, and the real-data smoke test, see the
command examples in the root `../README.md`.

---

## Skills demonstrated

**Data analysis and statistics:** exploratory analysis, descriptive and inferential thinking, variance decomposition (between-subject vs. seed vs. fold), paired comparisons, effect sizes in context
**Machine learning:** feature engineering (band power, CSP), regularized LDA, SVM, CNNs in PyTorch, early stopping, nested cross-validation, multi-seed evaluation
**Data engineering:** reproducible pipelines, provenance tracking, configuration manifests, automated result audits
**Tools:** Python, pandas, NumPy, scikit-learn, PyTorch, MNE, MOABB, Matplotlib, Jupyter, CUDA
**Communication:** clear tables and figures, explicit limitations, claims scoped to the evidence

---

## References

- Lawhern, V. J. et al. (2018). *EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces.* Journal of Neural Engineering, 15(5).
- Brunner, C. et al. (2008). *BCI Competition 2008 – Graz data set A.*
- Jayaram, V. & Barachant, A. (2018). *MOABB: trustworthy algorithm benchmarking for BCIs.* Journal of Neural Engineering, 15(6).
