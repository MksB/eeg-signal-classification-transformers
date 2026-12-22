# EEG Motor-Imagery Classification — Standalone Python Scripts

This archive contains the individual Python programs extracted from the cleaned
Colab notebooks for **EEG Motor-Imagery Classification: Classical ML vs. EEGNet**.
Notebook-only commands (for example `%pip`, `!python`, and Google Colab download
helpers) are not included as source modules. The analysis workflows that were
originally notebook-only are provided as regular Python command-line scripts.

## Project layout

```text
EEG_Motor_Imagery_Classification/
├── README.md
├── requirements.txt
└── src/
    ├── README.md
    ├── PROJECT_README.md
    ├── requirements.txt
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

## Setup

Use Python 3.10 or later. From the extracted archive's root directory:

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**PyTorch/CUDA:** install the PyTorch build that matches the target machine and
CUDA runtime. The requirements file includes `torch` but does not pin a CUDA
wheel because the correct installation command is platform-dependent.

## Run order

Run commands from the extracted archive's root directory. The scripts use the
project-relative data and results paths shown below.

### 1. Explore a recording

```bash
python src/01_exploration/dataset_exploration.py
python src/01_exploration/descriptive_statistics_subject_1.py
```

Both scripts default to Subject 1, session `0train`, run `0`. The subject, session,
and run can be changed with `--subject`, `--session`, and `--run`.

### 2. Preprocess the data

The preprocessing script processes one subject/session at a time:

```bash
python src/02_preprocessing/preprocessing.py \
    --subject 1 --session 0train --output-dir data/processed
```

For the nine-subject within-session analysis, repeat this command for subjects
1 through 9. For cross-session classical evaluation, preprocess session `1test`
for the same subjects as well.

### 3. Run the classical baselines

Example for Subject 1:

```bash
python src/03_classical_ml/milestone3_classical_baselines.py \
    --epochs-file data/processed/sub-01_ses-0train_epo.fif \
    --output-dir results/classical/sub-01_ses-0train
```

The CSP subject-comparison script has two modes: `csp-patterns` for the
Subject-1 visualization and `subject-benchmark` for the multi-subject LOGO run.

```bash
python src/03_classical_ml/milestone3_1_csp_subject_comparison.py \
    --mode subject-benchmark \
    --epochs-dir data/processed \
    --output-dir results/milestone3_1
```

Group-level CSP interpretability:

```bash
python src/03_classical_ml/milestone3_1_2_csp_group_interpretability.py \
    --epochs-dir data/processed \
    --output-dir results/milestone3_1_2
```

After the subject benchmark, export the classical comparison table:

```bash
python src/03_classical_ml/export_classical_reference_table.py
```

For the cross-session evaluation, first preprocess `1test` for all nine subjects,
then run:

```bash
python src/03_classical_ml/milestone3_final_evaluation.py \
    --epochs-dir data/processed \
    --within-summary results/milestone3_1/subject_summary.csv \
    --output-dir results/milestone3_final
```

### 4. Validate and smoke-test EEGNet

Run the synthetic-data technical validation:

```bash
python src/04_eegnet/model_training/validate_eegnet.py \
    --output-dir results/milestone4_1_validation
```

To run the real-data smoke test, first create the required preprocessed epochs,
then see the script's command-line options:

```bash
python src/04_eegnet/model_training/real_data_smoke_test.py --help
```

An exploratory three-fold run-grouped training demonstration is also available:

```bash
python src/04_eegnet/model_training/eegnet_grouped_training_demo.py \
    --epochs-file data/processed/sub-01_ses-0train_epo.fif
```

This demonstration is not the final nine-subject benchmark.

### 5. Run and audit the EEGNet benchmark

The full benchmark expects the preprocessed epoch files for all nine subjects
and requires CUDA. It intentionally does not silently fall back to CPU.

```bash
python src/04_eegnet/benchmark/milestone4_2_eegnet_logo_cuda.py \
    --epochs-dir data/processed \
    --output-dir results/milestone4_2_benchmark \
    --subjects 1,2,3,4,5,6,7,8,9 \
    --seeds 2026,2027,2028,2029,2030 \
    --device cuda

python src/04_eegnet/benchmark/audit_m42_results.py \
    results/milestone4_2_benchmark
```

## Important implementation note: two EEGNet modules

There are two separate `eegnet.py` files because the notebooks contain two
distinct interfaces for the EEGNet implementation:

- `04_eegnet/model_training/eegnet.py` is the configurable model used by the technical
  validation, real-data smoke test, and exploratory grouped-training demo.
- `04_eegnet/benchmark/eegnet.py` is the model interface used by the CUDA LOGO benchmark
  and its independent audit.

Keep both EEGNet modules in their existing folders. The corresponding scripts import
the module from their own folder; the two files are not interchangeable drop-in
replacements.

The repeated `02_preprocessing/preprocessing.py`,
`04_eegnet/model_training/eegnet_data.py`,
`04_eegnet/model_training/eegnet_training.py`, and model/validation cells in
several notebooks have been deduplicated in this archive. Each shared program is included once in its logical location.

## Scope of validation

The extracted scripts were checked for Python syntax and for notebook-only
commands. This packaging step does not rerun the complete MOABB preprocessing,
all classical benchmarks, or the 270-fold CUDA EEGNet benchmark. Run the
workflows in your target environment before treating results as reproduced.

The supplied project-level README is retained alongside this file as `PROJECT_README.md`.
It describes the scientific project, reported metrics, limitations, and
references; figures and result files mentioned there are part of the full
project repository and are not bundled in this Python-source archive.
