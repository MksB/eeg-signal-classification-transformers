# Reproducibility, audit and provenance

## What is archived

The results package contains figures, CSV result tables, JSON configuration records, preprocessing provenance, manifests and the independent M4.2 audit output. In the supplied results archive there are 33 main figures, 5 preserved original source renderings and 91 CSV files under `tables/`.

The detailed indexes are:

- `results/docs/FIGURE_CATALOG.md`
- `results/docs/TABLE_CATALOG.md`
- `results/metadata/manifests/figure_manifest.json`
- `results/metadata/manifests/table_manifest.csv`
- `results/metadata/manifests/file_checksums.csv`

## EEGNet M4.2 audit

The archived audit (`results/metadata/audit/m4_2_final_audit.json`) reports the following checks:

| Check | Archived result |
|---|---|
| Subjects completed | 9 (subjects 1–9) |
| Seeds | 5 (2026–2030) |
| Subject/seed groups | 45 |
| Outer folds | 270 (6 per subject/seed group) |
| OOF prediction records | 12,960 (288 per subject/seed group) |
| Duplicate subject/seed/epoch prediction keys | 0 |
| Inner training / validation size | 192 / 48 trials |
| Final outer refit / test size | 240 / 48 trials |
| Final checkpoints | 270; all 270 loaded successfully |
| Checkpoint weights | Finite values |
| Predicted probabilities | Finite; row sums within approximately 1.35 × 10⁻⁷ of 1 |
| Recomputed metrics | Agreement with exported metrics to numerical precision (maximum differences around 10⁻¹⁶) |
| Fold/history consistency errors | 0 |

These checks demonstrate consistency of the archived predictions, fold metadata, metrics and final checkpoints. They do not prove that the entire historical computation was free from all possible data, software or evaluation issues.

## Provenance caveats

Several items needed for full byte-for-byte reproduction are not present in the supplied archive:

1. **Preprocessing sidecar linkage:** the M4.2 `input_validation.csv` records contain no preprocessing configuration path or SHA-256 hash for any of the nine input FIF files.
2. **Raw processed input files:** the M4.2 source FIF files are not included in the results archive, so their hashes cannot be verified from this package.
3. **Historical runtime script identity:** the reviewed benchmark source snapshot does not match every checkpoint naming/payload detail in the archived run. The available evidence supports a reconstructed configuration, but does not prove that the snapshot is byte-for-byte the exact script executed for the historical run.
4. **Incomplete original run configuration:** the original M4.2 run config directly records completed subjects/seeds, CUDA device, Tesla T4 GPU, PyTorch `2.14.1+cu130`, CUDA `13.0`, checkpoint saving and expected model parameter count. Several training hyperparameters are reconstructed from the reviewed source snapshot rather than stored in that original config.
5. **Missing environment versions:** Python, MNE, NumPy, pandas and scikit-learn versions are not recorded in the original M4.2 run config. Do not infer historical versions from the current environment.
6. **Classical reference hand-off:** the original M4.2 run archive did not include the optional M3 reference CSV used by the comparison feature. The consolidated results package supplied for this project does include the classical subject/fold result tables used for the documented comparison. The exact original hand-off file and its hash are not part of the archived M4.2 run.

The files under `results/metadata/configuration/` distinguish directly recorded fields from values reconstructed from source evidence. In particular, `experiment_config_reconstructed_with_evidence.json` includes evidence notes and known limitations.

## How to reproduce the workflow

1. Install the dependencies in the target environment. Install a PyTorch build compatible with the target CUDA runtime if running the GPU benchmark.
2. Download/load BNCI2014_001 through MOABB.
3. Run `src/02_preprocessing/preprocessing.py` for each required subject/session.
4. Run the classical workflows under `src/03_classical_ml/` using the saved FIF epochs.
5. Run the technical EEGNet checks and smoke test under `src/04_eegnet/model_training/`.
6. Run the full benchmark with `src/04_eegnet/benchmark/milestone4_2_eegnet_logo_cuda.py` and audit its output with `audit_m42_results.py`.

The exact command-line arguments and expected paths are documented in the Python-source archive README. The final M4.2 benchmark is CUDA-oriented and does not silently fall back to CPU when CUDA is required.

## Reporting rule

Always report the evaluation protocol, aggregation level, number of subjects and number of seeds next to headline values. For EEGNet, report between-subject SD separately from within-subject seed SD. Never treat seeds, runs or folds as additional independent subjects.
