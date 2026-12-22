# Table and data-file catalog

This catalog lists the CSV/JSON result tables included in the organized results package. “Rows” and “columns” are reported for CSV files. JSON files are listed as structured metadata rather than tabular data.

## Classical ML — within-session

| File | Rows | Columns | Description |
|---|---:|---:|---|
| [`tables/classical_ml/within_session/fold_metrics_all_subjects.csv`](../tables/classical_ml/within_session/fold_metrics_all_subjects.csv) | 216 | 9 | Fold-level accuracy, balanced accuracy and macro-F1 for all subject/model/fold combinations. |
| [`tables/classical_ml/within_session/group_summary_calculated.csv`](../tables/classical_ml/within_session/group_summary_calculated.csv) | 4 | 4 | Group mean and between-subject SD calculated from nine subject-level within-session results. |
| [`tables/classical_ml/within_session/group_summary_documented.csv`](../tables/classical_ml/within_session/group_summary_documented.csv) | 4 | 4 | Rounded M3 within-session reference values transcribed in the source project documentation. |
| [`tables/classical_ml/within_session/out_of_fold_predictions_all_subjects.csv`](../tables/classical_ml/within_session/out_of_fold_predictions_all_subjects.csv) | 10368 | 9 | Trial-level predicted and true class labels for the pooled within-session classical evaluation. |
| [`tables/classical_ml/within_session/subject_01/confusion_matrices/bandpower_lda.csv`](../tables/classical_ml/within_session/subject_01/confusion_matrices/bandpower_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_01/confusion_matrices/bandpower_svm.csv`](../tables/classical_ml/within_session/subject_01/confusion_matrices/bandpower_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_01/confusion_matrices/csp_lda.csv`](../tables/classical_ml/within_session/subject_01/confusion_matrices/csp_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_01/confusion_matrices/csp_svm.csv`](../tables/classical_ml/within_session/subject_01/confusion_matrices/csp_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_01/fold_metrics.csv`](../tables/classical_ml/within_session/subject_01/fold_metrics.csv) | 24 | 8 | Six held-out-run folds for subject 1 only. |
| [`tables/classical_ml/within_session/subject_01/model_metrics.csv`](../tables/classical_ml/within_session/subject_01/model_metrics.csv) | 4 | 10 | Four-model metric summary for subject 1 only. |
| [`tables/classical_ml/within_session/subject_01/out_of_fold_predictions.csv`](../tables/classical_ml/within_session/subject_01/out_of_fold_predictions.csv) | 1152 | 8 | Trial-level predictions for subject 1 only. |
| [`tables/classical_ml/within_session/subject_02/confusion_matrices/bandpower_lda.csv`](../tables/classical_ml/within_session/subject_02/confusion_matrices/bandpower_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_02/confusion_matrices/bandpower_svm.csv`](../tables/classical_ml/within_session/subject_02/confusion_matrices/bandpower_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_02/confusion_matrices/csp_lda.csv`](../tables/classical_ml/within_session/subject_02/confusion_matrices/csp_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_02/confusion_matrices/csp_svm.csv`](../tables/classical_ml/within_session/subject_02/confusion_matrices/csp_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_03/confusion_matrices/bandpower_lda.csv`](../tables/classical_ml/within_session/subject_03/confusion_matrices/bandpower_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_03/confusion_matrices/bandpower_svm.csv`](../tables/classical_ml/within_session/subject_03/confusion_matrices/bandpower_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_03/confusion_matrices/csp_lda.csv`](../tables/classical_ml/within_session/subject_03/confusion_matrices/csp_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_03/confusion_matrices/csp_svm.csv`](../tables/classical_ml/within_session/subject_03/confusion_matrices/csp_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_04/confusion_matrices/bandpower_lda.csv`](../tables/classical_ml/within_session/subject_04/confusion_matrices/bandpower_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_04/confusion_matrices/bandpower_svm.csv`](../tables/classical_ml/within_session/subject_04/confusion_matrices/bandpower_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_04/confusion_matrices/csp_lda.csv`](../tables/classical_ml/within_session/subject_04/confusion_matrices/csp_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_04/confusion_matrices/csp_svm.csv`](../tables/classical_ml/within_session/subject_04/confusion_matrices/csp_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_05/confusion_matrices/bandpower_lda.csv`](../tables/classical_ml/within_session/subject_05/confusion_matrices/bandpower_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_05/confusion_matrices/bandpower_svm.csv`](../tables/classical_ml/within_session/subject_05/confusion_matrices/bandpower_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_05/confusion_matrices/csp_lda.csv`](../tables/classical_ml/within_session/subject_05/confusion_matrices/csp_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_05/confusion_matrices/csp_svm.csv`](../tables/classical_ml/within_session/subject_05/confusion_matrices/csp_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_06/confusion_matrices/bandpower_lda.csv`](../tables/classical_ml/within_session/subject_06/confusion_matrices/bandpower_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_06/confusion_matrices/bandpower_svm.csv`](../tables/classical_ml/within_session/subject_06/confusion_matrices/bandpower_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_06/confusion_matrices/csp_lda.csv`](../tables/classical_ml/within_session/subject_06/confusion_matrices/csp_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_06/confusion_matrices/csp_svm.csv`](../tables/classical_ml/within_session/subject_06/confusion_matrices/csp_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_07/confusion_matrices/bandpower_lda.csv`](../tables/classical_ml/within_session/subject_07/confusion_matrices/bandpower_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_07/confusion_matrices/bandpower_svm.csv`](../tables/classical_ml/within_session/subject_07/confusion_matrices/bandpower_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_07/confusion_matrices/csp_lda.csv`](../tables/classical_ml/within_session/subject_07/confusion_matrices/csp_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_07/confusion_matrices/csp_svm.csv`](../tables/classical_ml/within_session/subject_07/confusion_matrices/csp_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_08/confusion_matrices/bandpower_lda.csv`](../tables/classical_ml/within_session/subject_08/confusion_matrices/bandpower_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_08/confusion_matrices/bandpower_svm.csv`](../tables/classical_ml/within_session/subject_08/confusion_matrices/bandpower_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_08/confusion_matrices/csp_lda.csv`](../tables/classical_ml/within_session/subject_08/confusion_matrices/csp_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_08/confusion_matrices/csp_svm.csv`](../tables/classical_ml/within_session/subject_08/confusion_matrices/csp_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_09/confusion_matrices/bandpower_lda.csv`](../tables/classical_ml/within_session/subject_09/confusion_matrices/bandpower_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_09/confusion_matrices/bandpower_svm.csv`](../tables/classical_ml/within_session/subject_09/confusion_matrices/bandpower_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_09/confusion_matrices/csp_lda.csv`](../tables/classical_ml/within_session/subject_09/confusion_matrices/csp_lda.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_09/confusion_matrices/csp_svm.csv`](../tables/classical_ml/within_session/subject_09/confusion_matrices/csp_svm.csv) | 4 | 5 | Subject-specific classical confusion-matrix counts; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/within_session/subject_metrics_all_subjects.csv`](../tables/classical_ml/within_session/subject_metrics_all_subjects.csv) | 36 | 11 | Within-session metrics for every subject and classical model. |

## Classical ML — cross-session

| File | Rows | Columns | Description |
|---|---:|---:|---|
| [`tables/classical_ml/cross_session/group_summary_calculated.csv`](../tables/classical_ml/cross_session/group_summary_calculated.csv) | 4 | 8 | Group metrics across nine subjects for the cross-session protocol. |
| [`tables/classical_ml/cross_session/group_summary_documented.csv`](../tables/classical_ml/cross_session/group_summary_documented.csv) | 4 | 7 | Rounded cross-session classical reference summary from the project documentation. |
| [`tables/classical_ml/cross_session/pooled_confusion_matrices/bandpower_lda.csv`](../tables/classical_ml/cross_session/pooled_confusion_matrices/bandpower_lda.csv) | 4 | 5 | Pooled cross-session confusion matrix; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/cross_session/pooled_confusion_matrices/bandpower_svm.csv`](../tables/classical_ml/cross_session/pooled_confusion_matrices/bandpower_svm.csv) | 4 | 5 | Pooled cross-session confusion matrix; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/cross_session/pooled_confusion_matrices/csp_lda.csv`](../tables/classical_ml/cross_session/pooled_confusion_matrices/csp_lda.csv) | 4 | 5 | Pooled cross-session confusion matrix; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/cross_session/pooled_confusion_matrices/csp_svm.csv`](../tables/classical_ml/cross_session/pooled_confusion_matrices/csp_svm.csv) | 4 | 5 | Pooled cross-session confusion matrix; rows are true classes and columns are predicted classes. |
| [`tables/classical_ml/cross_session/predictions_all_subjects.csv`](../tables/classical_ml/cross_session/predictions_all_subjects.csv) | 10368 | 9 | Trial-level predictions from the cross-session classical evaluation. |
| [`tables/classical_ml/cross_session/subject_metrics.csv`](../tables/classical_ml/cross_session/subject_metrics.csv) | 36 | 11 | Per-subject cross-session accuracy, balanced accuracy and macro-F1. |

## Within-session versus cross-session protocol comparison

| File | Rows | Columns | Description |
|---|---:|---:|---|
| [`tables/classical_ml/protocol_comparison/within_vs_cross_paired_subject_differences.csv`](../tables/classical_ml/protocol_comparison/within_vs_cross_paired_subject_differences.csv) | 36 | 5 | Paired within-versus-cross accuracy differences for each subject and model. |
| [`tables/classical_ml/protocol_comparison/within_vs_cross_subject_metrics.csv`](../tables/classical_ml/protocol_comparison/within_vs_cross_subject_metrics.csv) | 72 | 4 | Per-subject accuracy values for within-session and cross-session protocols. |
| [`tables/classical_ml/protocol_comparison/within_vs_cross_summary.csv`](../tables/classical_ml/protocol_comparison/within_vs_cross_summary.csv) | 4 | 8 | Group-level comparison of within-session and cross-session results, including the paired difference. |

## CSP interpretability

| File | Rows | Columns | Description |
|---|---:|---:|---|
| [`tables/csp_interpretability/component_power_by_class_all_subjects.csv`](../tables/csp_interpretability/component_power_by_class_all_subjects.csv) | 144 | 8 | Component power means, SDs, medians and epoch counts by subject/component/class. |
| [`tables/csp_interpretability/component_power_by_run_and_class_all_subjects.csv`](../tables/csp_interpretability/component_power_by_run_and_class_all_subjects.csv) | 864 | 8 | Component power summary by subject, component, run and class. |
| [`tables/csp_interpretability/group_level/all_subjects_aligned_normalized_patterns.csv`](../tables/csp_interpretability/group_level/all_subjects_aligned_normalized_patterns.csv) | 792 | 5 | Normalized channel patterns after cross-subject component alignment. |
| [`tables/csp_interpretability/group_level/group_mean_normalized_patterns.csv`](../tables/csp_interpretability/group_level/group_mean_normalized_patterns.csv) | 22 | 5 | Group mean normalized spatial pattern values. |
| [`tables/csp_interpretability/group_level/group_sd_normalized_patterns.csv`](../tables/csp_interpretability/group_level/group_sd_normalized_patterns.csv) | 22 | 5 | Across-subject SD of normalized spatial pattern values. |
| [`tables/csp_interpretability/group_level/pairwise_topography_similarity_matrix.csv`](../tables/csp_interpretability/group_level/pairwise_topography_similarity_matrix.csv) | 9 | 10 | Pairwise absolute correlation matrix between matched CSP topographies. |
| [`tables/csp_interpretability/group_level/subject_component_alignment.csv`](../tables/csp_interpretability/group_level/subject_component_alignment.csv) | 36 | 7 | Subject-specific to group-component mapping, correlation and sign-flip metadata. |
| [`tables/csp_interpretability/group_level/subject_medoid_similarity_summary.csv`](../tables/csp_interpretability/group_level/subject_medoid_similarity_summary.csv) | 9 | 3 | Similarity summary for each subject and selected medoid flag. |
| [`tables/csp_interpretability/subject_01/component_power_by_class_selected_run.csv`](../tables/csp_interpretability/subject_01/component_power_by_class_selected_run.csv) | 6 | 9 | Subject 1 component power statistics split by imagery class. |
| [`tables/csp_interpretability/subject_01/csp_patterns_selected_run.csv`](../tables/csp_interpretability/subject_01/csp_patterns_selected_run.csv) | 22 | 5 | CSP channel-by-component pattern values for subject 1 and the selected run. |
| [`tables/csp_interpretability/subject_level/subject_01_channel_patterns.csv`](../tables/csp_interpretability/subject_level/subject_01_channel_patterns.csv) | 88 | 4 | Channel-by-component raw CSP pattern values for subject 1. |
| [`tables/csp_interpretability/subject_level/subject_02_channel_patterns.csv`](../tables/csp_interpretability/subject_level/subject_02_channel_patterns.csv) | 88 | 4 | Channel-by-component raw CSP pattern values for subject 2. |
| [`tables/csp_interpretability/subject_level/subject_03_channel_patterns.csv`](../tables/csp_interpretability/subject_level/subject_03_channel_patterns.csv) | 88 | 4 | Channel-by-component raw CSP pattern values for subject 3. |
| [`tables/csp_interpretability/subject_level/subject_04_channel_patterns.csv`](../tables/csp_interpretability/subject_level/subject_04_channel_patterns.csv) | 88 | 4 | Channel-by-component raw CSP pattern values for subject 4. |
| [`tables/csp_interpretability/subject_level/subject_05_channel_patterns.csv`](../tables/csp_interpretability/subject_level/subject_05_channel_patterns.csv) | 88 | 4 | Channel-by-component raw CSP pattern values for subject 5. |
| [`tables/csp_interpretability/subject_level/subject_06_channel_patterns.csv`](../tables/csp_interpretability/subject_level/subject_06_channel_patterns.csv) | 88 | 4 | Channel-by-component raw CSP pattern values for subject 6. |
| [`tables/csp_interpretability/subject_level/subject_07_channel_patterns.csv`](../tables/csp_interpretability/subject_level/subject_07_channel_patterns.csv) | 88 | 4 | Channel-by-component raw CSP pattern values for subject 7. |
| [`tables/csp_interpretability/subject_level/subject_08_channel_patterns.csv`](../tables/csp_interpretability/subject_level/subject_08_channel_patterns.csv) | 88 | 4 | Channel-by-component raw CSP pattern values for subject 8. |
| [`tables/csp_interpretability/subject_level/subject_09_channel_patterns.csv`](../tables/csp_interpretability/subject_level/subject_09_channel_patterns.csv) | 88 | 4 | Channel-by-component raw CSP pattern values for subject 9. |

## Model comparison

| File | Rows | Columns | Description |
|---|---:|---:|---|
| [`tables/model_comparison/eegnet_minus_classical_paired_subject_differences.csv`](../tables/model_comparison/eegnet_minus_classical_paired_subject_differences.csv) | 4 | 7 | Paired subject-level accuracy differences (percentage points), EEGNet minus each classical model. |
| [`tables/model_comparison/within_session_accuracy_by_subject.csv`](../tables/model_comparison/within_session_accuracy_by_subject.csv) | 9 | 6 | Classical and EEGNet within-session accuracy by subject; classical values are two-decimal project references. |
| [`tables/model_comparison/within_session_group_accuracy.csv`](../tables/model_comparison/within_session_group_accuracy.csv) | 5 | 5 | Group mean and between-subject SD for the within-session model comparison. |

## EEGNet

| File | Rows | Columns | Description |
|---|---:|---:|---|
| [`tables/eegnet/details/confusion_matrices_by_seed.csv`](../tables/eegnet/details/confusion_matrices_by_seed.csv) | 80 | 5 | EEGNet confusion matrix values by seed and class pair. |
| [`tables/eegnet/details/fold_training_and_test_metrics.csv`](../tables/eegnet/details/fold_training_and_test_metrics.csv) | 270 | 19 | Per-fold inner validation, early stopping, final refit and held-out test metrics. |
| [`tables/eegnet/details/training_history_by_seed.csv`](../tables/eegnet/details/training_history_by_seed.csv) | 133 | 6 | Epoch-level loss and accuracy traces for preliminary EEGNet training. |
| [`tables/eegnet/headline/group_metrics_by_seed.csv`](../tables/eegnet/headline/group_metrics_by_seed.csv) | 5 | 8 | Across-subject EEGNet summary for each seed. |
| [`tables/eegnet/headline/group_metrics_corrected.csv`](../tables/eegnet/headline/group_metrics_corrected.csv) | 3 | 6 | Canonical EEGNet group results using mean-over-seeds within subject followed by equal-weighted aggregation across subjects. |
| [`tables/eegnet/headline/pooled_class_performance.csv`](../tables/eegnet/headline/pooled_class_performance.csv) | 4 | 5 | Pooled per-class precision, recall, F1 and support. |
| [`tables/eegnet/headline/pooled_confusion_matrix_counts.csv`](../tables/eegnet/headline/pooled_confusion_matrix_counts.csv) | 4 | 5 | Pooled EEGNet confusion matrix counts, across subjects and repeated seeds. |
| [`tables/eegnet/headline/pooled_confusion_matrix_row_normalized.csv`](../tables/eegnet/headline/pooled_confusion_matrix_row_normalized.csv) | 4 | 5 | Pooled EEGNet confusion matrix with each true-class row normalized to proportions. |
| [`tables/eegnet/headline/seed_variability_summary.csv`](../tables/eegnet/headline/seed_variability_summary.csv) | 3 | 7 | Descriptive variability across repeated initializations; seeds are not independent subjects. |
| [`tables/eegnet/headline/subject_metrics_corrected.csv`](../tables/eegnet/headline/subject_metrics_corrected.csv) | 9 | 9 | Canonical corrected EEGNet subject-level mean and SD over five seeds. |
| [`tables/eegnet/headline/subject_seed_metrics.csv`](../tables/eegnet/headline/subject_seed_metrics.csv) | 45 | 6 | EEGNet metrics by subject and training seed. |
| [`tables/eegnet/historical_original/seed_group_summary_original.csv`](../tables/eegnet/historical_original/seed_group_summary_original.csv) | 5 | 4 | Original EEGNet seed summary before the corrected aggregation; historical reference only. |
| [`tables/eegnet/historical_original/subject_summary_original.csv`](../tables/eegnet/historical_original/subject_summary_original.csv) | 9 | 4 | Original EEGNet subject summary before the corrected aggregation; historical reference only. |
| [`tables/eegnet/preliminary_m4_1/real_data_smoke_test_complete.json`](../tables/eegnet/preliminary_m4_1/real_data_smoke_test_complete.json) | — | — | Preliminary smoke-test best epoch and validation-loss details. |
| [`tables/eegnet/preliminary_m4_1/real_data_smoke_test_metrics.json`](../tables/eegnet/preliminary_m4_1/real_data_smoke_test_metrics.json) | — | — | Preliminary real-data smoke-test validation losses. |
| [`tables/eegnet/preliminary_m4_1/seed_summary.csv`](../tables/eegnet/preliminary_m4_1/seed_summary.csv) | 3 | 4 | Preliminary M4.1 smoke-test seed details; not the final M4.2 benchmark. |

## Reading the CSV files

- Percentages are stored either as 0–1 proportions or as 0–100 percentage values; check the column names and the source-specific descriptions before comparing values.
- Classical subject-level and fold-level metrics are stored as proportions in the numerical CSVs; some presentation tables use percentage units.
- The pooled EEGNet predictions include five repeated seeds on the same underlying epochs. They are not independent participants or unique epochs.
- Historical EEGNet summaries are kept in a clearly labelled folder and are not the canonical source for the headline results.
