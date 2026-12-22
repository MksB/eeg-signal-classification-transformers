# Results and model comparison

## How to read the results

The main comparison is **within-session in `0train`**. Four classical models and EEGNet were evaluated on the same nine subjects and the same six-run outer split principle. EEGNet uses additional run-based inner validation and a final refit. The cross-session results are shown separately because only the classical models were evaluated on that protocol.

Accuracy values below are expressed as percentages. SD values are sample standard deviations across the nine subjects and are reported in percentage points (pp), unless explicitly stated otherwise.

## Main within-session comparison

| Model | Mean accuracy | SD between subjects |
|---|---:|---:|
| Bandpower + LDA | 53.55% | 11.84 pp |
| Bandpower + SVM | 42.82% | 9.03 pp |
| CSP + LDA | 60.30% | 15.74 pp |
| CSP + SVM | 60.22% | 17.42 pp |
| **EEGNet** | **70.33%** | **0.87 pp** |

![Within-session group comparison](../results/figures/model_comparison/within_session_classical_vs_eegnet_accuracy.png)

EEGNet's group mean is higher than the four classical reference means. The descriptive paired differences based on the nine subject-level values are:

| Comparison | EEGNet minus classical | Subjects where EEGNet is higher |
|---|---:|---:|
| Bandpower + LDA | +16.78 pp | 9 / 9 |
| Bandpower + SVM | +27.51 pp | 9 / 9 |
| CSP + LDA | +10.03 pp | 5 / 9 |
| CSP + SVM | +10.11 pp | 5 / 9 |

The average advantage over CSP does not mean EEGNet wins for every subject. The results are descriptive and no paired significance test or subject-level bootstrap confidence interval was performed.

Source tables:

- [`within_session_group_accuracy.csv`](../results/tables/model_comparison/within_session_group_accuracy.csv)
- [`within_session_accuracy_by_subject.csv`](../results/tables/model_comparison/within_session_accuracy_by_subject.csv)
- [`eegnet_minus_classical_paired_subject_differences.csv`](../results/tables/model_comparison/eegnet_minus_classical_paired_subject_differences.csv)

## EEGNet subject-level results

Accuracy is averaged over five seeds within each subject. The SD shown here is the SD across those five seed results, not the between-subject SD.

| Subject | Accuracy mean ± seed SD | Macro-F1 mean |
|---:|---:|---:|
| 1 | 70.14 ± 1.85% | 69.49% |
| 2 | 69.72 ± 2.77% | 68.96% |
| 3 | 70.21 ± 1.33% | 69.46% |
| 4 | 69.72 ± 1.73% | 69.04% |
| 5 | 70.42 ± 1.24% | 69.62% |
| 6 | 70.07 ± 3.42% | 69.46% |
| 7 | 70.07 ± 1.95% | 69.42% |
| 8 | 72.57 ± 2.17% | 71.95% |
| 9 | 70.07 ± 1.05% | 69.32% |

Seven of nine subject means are at least 70%. The 70% line is a project-specific reference target; it is not a general standard for acceptable EEG classification.

![EEGNet accuracy by subject and seed](../results/figures/eegnet/evaluation/subject_accuracy_by_seed.png)

## Class-wise EEGNet performance

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Left hand | 80.91% | 62.78% | 70.70% |
| Right hand | 68.69% | 90.31% | 78.03% |
| Feet | 61.27% | 50.43% | 55.32% |
| Tongue | 71.64% | 77.81% | 74.60% |

![Pooled EEGNet confusion matrix](../results/figures/eegnet/evaluation/pooled_confusion_matrix.png)

The lowest recall is for `feet` (50.43%). The row-normalized confusion matrix shows that 30.00% of `feet` predictions are assigned to `tongue`; 30.77% of `left_hand` is assigned to `right_hand`. The matrix pools predictions across subjects and five seeds. Repeated predictions for the same trial are included, so the pooled counts are descriptive error summaries rather than independent observations.

## Classical cross-session results

Classical models were trained on the full `0train` session and evaluated on `1test` for the same subject.

| Model | Accuracy mean ± SD | Macro-F1 mean ± SD |
|---|---:|---:|
| Bandpower + LDA | 52.43 ± 13.68% | 51.40 ± 13.79% |
| Bandpower + SVM | 43.67 ± 11.29% | 42.17 ± 11.07% |
| CSP + LDA | 57.95 ± 12.85% | 54.78 ± 14.72% |
| CSP + SVM | 56.87 ± 11.42% | 53.60 ± 13.00% |

![Within-session vs. cross-session classical accuracy](../results/figures/classical_ml/cross_session/within_vs_cross_session_accuracy.png)

No EEGNet cross-session result exists in the supplied project. Do not extend these values to an EEGNet cross-session claim.

## CSP interpretability results

CSP pattern comparisons are exploratory and separate from model-performance estimates. After component matching and sign alignment, the mean off-diagonal absolute pairwise similarity between subjects is approximately 0.700. Subject 7 is the selected medoid. The average absolute correlation to the medoid is highest for group component 3 (approximately 0.872).

![Group-mean CSP patterns](../results/figures/csp_interpretability/group_level/group_mean_csp_topomaps.png)

These are sensor-space spatial patterns. They should not be described as direct maps of cortical sources or treated as evidence of shared neural mechanisms.

## Important interpretation flag: narrow EEGNet between-subject spread

The EEGNet group SD is 0.87 pp, and the nine subject means fall in the narrow range 69.72–72.57%. This is much narrower than the 9–17 pp between-subject SDs of the classical models. The within-subject seed SD is larger (mean 1.95 pp), and the individual outer-fold accuracy SD is about 7.20 pp across 270 folds.

This narrow subject-level spread is an important observation, not an automatic quality signal. The independent audit verifies the integrity of exported predictions, fold counts, metrics and checkpoints. It does not establish that the historical data pipeline is free from every possible source of optimism or leakage. The result should therefore be presented with this caveat and, in follow-up work, checked with shuffled-label controls, simple baseline/sanity checks and a focused review of the complete data path.

## Key limitations of the comparison

- Only nine subjects from one dataset are represented.
- The direct five-model comparison is within-session only.
- EEGNet's inner validation and final-refit procedure differs from the fixed classical pipeline training procedure, although both use the same outer run-wise split principle.
- No inferential significance test was performed.
- Five EEGNet seeds are repeated initialisations on the same subjects and data, not independent samples.
- Fold-level observations have overlapping training sets and should not be treated as independent participants.

For detailed file-by-file descriptions, see the [figure catalog](../results/docs/FIGURE_CATALOG.md) and [table catalog](../results/docs/TABLE_CATALOG.md).
