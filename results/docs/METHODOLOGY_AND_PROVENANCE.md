# Methodology, result aggregation and provenance

## Dataset and preprocessing context

The project uses BNCI2014_001 / BCI Competition IV Dataset 2a, with nine subjects and four motor-imagery classes (`left_hand`, `right_hand`, `feet`, `tongue`). The recorded EEG input has 22 channels and a 250 Hz sampling rate. Each subject contributes 288 epochs in session `0train`, organised as six runs of 48 epochs. The recorded model input spans 0.5–3.5 seconds and contains 751 samples per epoch.

The earlier project workflow documents an 8–30 Hz FIR zero-phase band-pass filter and epoch extraction from 0.5 to 3.5 seconds after the cue. The final result archive verifies the input tensor structure, labels, run values, sampling rate and channel order. However, the preprocessing sidecar paths and SHA-256 hashes are missing for all nine subjects, and the source FIF files are not part of this archive. Therefore, the preprocessing settings are documented project settings but are not independently tied to each archived FIF file by a file-level hash.

## Classical within-session evaluation

- Protocol: within-subject Leave-One-Run-Out (LOGO) on session `0train`.
- Folds: six per subject and model.
- Per fold: 240 training epochs and 48 held-out test epochs.
- Models: Bandpower + LDA, Bandpower + SVM, CSP + LDA and CSP + SVM.
- The group summary is calculated from subject-level pooled out-of-fold results and gives each of the nine subjects equal weight.
- `subject_01/model_metrics.csv`, `subject_01/fold_metrics.csv` and `subject_01/out_of_fold_predictions.csv` are explicitly single-subject records. The `*_all_subjects` files contain the nine-subject collection.

## Classical cross-session evaluation

- Training session: `0train`.
- Test session: `1test`.
- Each subject contributes 288 training and 288 test epochs.
- This is a separate generalization protocol from within-session LOGO. Its numbers must not be mixed into a single headline score or presented as directly interchangeable.

## CSP interpretability

Subject-level CSP patterns are provided before group alignment. Group-level plots and tables use matched components and sign alignment so that components can be compared across subjects. The alignment tables record the subject-specific component order, correlation to the selected medoid and any sign multiplier. The selected medoid is subject 7 in the supplied outputs. Pattern similarity is an interpretability descriptor and is not a classification-performance metric.

## EEGNet M4.2 evaluation

- Subjects: 9.
- Seeds: 2026–2030 (five initializations).
- Outer evaluation: six Leave-One-Run-Out folds per subject and seed, for 270 outer folds in total.
- For each outer fold, the next run in sorted cyclic order is used for inner validation (48 epochs); the remaining four runs are used for inner training (192 epochs).
- A fresh model is then refit on the full outer training set (240 epochs) for the selected number of epochs and evaluated on the held-out run (48 epochs).
- Total OOF predictions recorded: 12,960 (9 subjects × 5 seeds × 288 epochs).

### Correct aggregation

For each metric, the five seed values are first averaged within each subject. The group mean and sample SD are then calculated across the nine subject means. This keeps subjects as the independent aggregation unit. Seed-to-seed variation is reported separately as descriptive initialization variability; seeds are not independent participants.

The pooled EEGNet confusion matrix and class metrics concatenate predictions across all five seeds. Each underlying trial is therefore predicted five times. The 12,960 rows are not 12,960 unique or independent epochs. Treat the pooled matrix as a descriptive error-pattern summary rather than a unique-trial test set.

## Key final metrics

| Model / protocol | Accuracy mean | SD between subjects | Macro-F1 mean | Macro-F1 SD |
|---|---:|---:|---:|---:|
| Bandpower + LDA, within-session | 53.55% | 11.84 pp | — | — |
| Bandpower + SVM, within-session | 42.82% | 9.03 pp | — | — |
| CSP + LDA, within-session | 60.30% | 15.74 pp | — | — |
| CSP + SVM, within-session | 60.22% | 17.42 pp | — | — |
| Bandpower + LDA, cross-session | 52.43% | 13.68 pp | 51.40% | 13.79 pp |
| Bandpower + SVM, cross-session | 43.67% | 11.29 pp | 42.17% | 11.07 pp |
| CSP + LDA, cross-session | 57.95% | 12.85 pp | 54.78% | 14.72 pp |
| CSP + SVM, cross-session | 56.87% | 11.42 pp | 53.60% | 13.00 pp |
| EEGNet, within-session | 70.33% | 0.87 pp | 69.64% | 0.89 pp |

Balanced accuracy for EEGNet is 70.33% ± 0.87 pp under the same subject-first aggregation.

## Audit and reproducibility

The supplied M4.2 audit reports:

- 12,960 OOF prediction rows and 45 subject/seed groups, each with 288 predictions.
- No duplicate prediction keys.
- No discrepancies between recomputed metrics and the stored subject/seed metrics beyond floating-point precision.
- No fold/history consistency errors and no validation-run successor mismatches.
- The selected best epoch matches the final refit epoch for all folds.
- 270 of 270 checkpoints were found and loaded; all tested tensor values were finite.

The original M4.2 configuration records the completed benchmark, subjects, seeds, CUDA device and GPU details. Some training hyperparameters in the reconstructed configuration are supported by the reviewed runner-source snapshot rather than the original run configuration. Exact executed-script identity is not proven by this result archive. Use the `evidence` labels and limitations inside `metadata/configuration/experiment_config_reconstructed_with_evidence.json`; do not present that file as a verbatim runtime dump.

## Interpretation limits

- The 70% marker in selected EEGNet plots is a project target, not an accepted universal benchmark threshold.
- EEGNet's group mean is approximately 10.03 percentage points above CSP + LDA and 10.11 points above CSP + SVM in the provided descriptive paired comparison. These differences are not significance tests.
- EEGNet is above CSP + LDA and CSP + SVM on five of nine subjects, not all nine.
- EEGNet cross-session results are not present. No claim about EEGNet cross-session performance is supported here.
- The classical comparison table carries forward M3 reference values rounded to two decimals. Subject-level and fold-level classical metrics are included elsewhere in this results package and should be preferred for exact re-analysis.
