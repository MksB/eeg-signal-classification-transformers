# Figure catalog

The main figure gallery contains **33 unique figures**. Images copied from the supplied archive are preserved as supplied. Five selected headline charts are re-rendered from archived CSV tables with English labels; their original versions are retained in `figures/_source_original/`.

## Classical ML — within-session

| Figure | Description | Evaluation scope |
|---|---|---|
| [`group_accuracy_mean_sd.png`](../figures/classical_ml/within_session/group/group_accuracy_mean_sd.png) | Mean pooled out-of-fold accuracy for four classical pipelines. Error bars denote sample SD between the nine subjects. | Within-session LOGO; nine subjects. |
| [`subject_accuracy_by_model.png`](../figures/classical_ml/within_session/group/subject_accuracy_by_model.png) | Each line shows one classical model; points are the subject-level pooled out-of-fold accuracies. | Within-session LOGO; nine subjects. |
| [`subject_01_confusion_matrices.png`](../figures/classical_ml/within_session/per_subject/subject_01_confusion_matrices.png) | Four confusion matrices for Bandpower+LDA, Bandpower+SVM, CSP+LDA and CSP+SVM. Counts aggregate the six held-out runs for this subject. | Within-session LOGO; subject-specific. |
| [`subject_02_confusion_matrices.png`](../figures/classical_ml/within_session/per_subject/subject_02_confusion_matrices.png) | Four confusion matrices for Bandpower+LDA, Bandpower+SVM, CSP+LDA and CSP+SVM. Counts aggregate the six held-out runs for this subject. | Within-session LOGO; subject-specific. |
| [`subject_03_confusion_matrices.png`](../figures/classical_ml/within_session/per_subject/subject_03_confusion_matrices.png) | Four confusion matrices for Bandpower+LDA, Bandpower+SVM, CSP+LDA and CSP+SVM. Counts aggregate the six held-out runs for this subject. | Within-session LOGO; subject-specific. |
| [`subject_04_confusion_matrices.png`](../figures/classical_ml/within_session/per_subject/subject_04_confusion_matrices.png) | Four confusion matrices for Bandpower+LDA, Bandpower+SVM, CSP+LDA and CSP+SVM. Counts aggregate the six held-out runs for this subject. | Within-session LOGO; subject-specific. |
| [`subject_05_confusion_matrices.png`](../figures/classical_ml/within_session/per_subject/subject_05_confusion_matrices.png) | Four confusion matrices for Bandpower+LDA, Bandpower+SVM, CSP+LDA and CSP+SVM. Counts aggregate the six held-out runs for this subject. | Within-session LOGO; subject-specific. |
| [`subject_06_confusion_matrices.png`](../figures/classical_ml/within_session/per_subject/subject_06_confusion_matrices.png) | Four confusion matrices for Bandpower+LDA, Bandpower+SVM, CSP+LDA and CSP+SVM. Counts aggregate the six held-out runs for this subject. | Within-session LOGO; subject-specific. |
| [`subject_07_confusion_matrices.png`](../figures/classical_ml/within_session/per_subject/subject_07_confusion_matrices.png) | Four confusion matrices for Bandpower+LDA, Bandpower+SVM, CSP+LDA and CSP+SVM. Counts aggregate the six held-out runs for this subject. | Within-session LOGO; subject-specific. |
| [`subject_08_confusion_matrices.png`](../figures/classical_ml/within_session/per_subject/subject_08_confusion_matrices.png) | Four confusion matrices for Bandpower+LDA, Bandpower+SVM, CSP+LDA and CSP+SVM. Counts aggregate the six held-out runs for this subject. | Within-session LOGO; subject-specific. |
| [`subject_09_confusion_matrices.png`](../figures/classical_ml/within_session/per_subject/subject_09_confusion_matrices.png) | Four confusion matrices for Bandpower+LDA, Bandpower+SVM, CSP+LDA and CSP+SVM. Counts aggregate the six held-out runs for this subject. | Within-session LOGO; subject-specific. |

## Classical ML — cross-session

| Figure | Description | Evaluation scope |
|---|---|---|
| [`cross_session_confusion_matrices.png`](../figures/classical_ml/cross_session/cross_session_confusion_matrices.png) | Pooled confusion matrices for the four classical models across nine subjects. The training session is 0train and the test session is 1test. | Cross-session; nine subjects. |
| [`within_vs_cross_session_accuracy.png`](../figures/classical_ml/cross_session/within_vs_cross_session_accuracy.png) | Bars show group mean and sample SD; points show subject-level accuracy for each protocol. A 25% chance reference is shown for the four-class task. | Classical models; 0train within-session LOGO versus 0train-to-1test cross-session. |

## CSP interpretability

| Figure | Description | Evaluation scope |
|---|---|---|
| [`csp_patterns_first_run.png`](../figures/csp_interpretability/subject_level/subject_01/csp_patterns_first_run.png) | CSP spatial patterns from subject 1 in the selected 0train data. Use the companion CSV for the numeric channel-by-component values. | Subject-level CSP interpretability. |
| [`component_power_by_class.png`](../figures/csp_interpretability/subject_level/subject_01/component_power_by_class.png) | Component power summaries split by motor-imagery class for the selected subject/run. | Subject-level CSP interpretability. |
| [`csp_patterns_raw.png`](../figures/csp_interpretability/subject_level/subject_01/csp_patterns_raw.png) | Four subject-specific CSP spatial patterns before cross-subject group alignment. | Subject-level CSP interpretability; raw component order. |
| [`csp_patterns_raw.png`](../figures/csp_interpretability/subject_level/subject_02/csp_patterns_raw.png) | Four subject-specific CSP spatial patterns before cross-subject group alignment. | Subject-level CSP interpretability; raw component order. |
| [`csp_patterns_raw.png`](../figures/csp_interpretability/subject_level/subject_03/csp_patterns_raw.png) | Four subject-specific CSP spatial patterns before cross-subject group alignment. | Subject-level CSP interpretability; raw component order. |
| [`csp_patterns_raw.png`](../figures/csp_interpretability/subject_level/subject_04/csp_patterns_raw.png) | Four subject-specific CSP spatial patterns before cross-subject group alignment. | Subject-level CSP interpretability; raw component order. |
| [`csp_patterns_raw.png`](../figures/csp_interpretability/subject_level/subject_05/csp_patterns_raw.png) | Four subject-specific CSP spatial patterns before cross-subject group alignment. | Subject-level CSP interpretability; raw component order. |
| [`csp_patterns_raw.png`](../figures/csp_interpretability/subject_level/subject_06/csp_patterns_raw.png) | Four subject-specific CSP spatial patterns before cross-subject group alignment. | Subject-level CSP interpretability; raw component order. |
| [`csp_patterns_raw.png`](../figures/csp_interpretability/subject_level/subject_07/csp_patterns_raw.png) | Four subject-specific CSP spatial patterns before cross-subject group alignment. | Subject-level CSP interpretability; raw component order. |
| [`csp_patterns_raw.png`](../figures/csp_interpretability/subject_level/subject_08/csp_patterns_raw.png) | Four subject-specific CSP spatial patterns before cross-subject group alignment. | Subject-level CSP interpretability; raw component order. |
| [`csp_patterns_raw.png`](../figures/csp_interpretability/subject_level/subject_09/csp_patterns_raw.png) | Four subject-specific CSP spatial patterns before cross-subject group alignment. | Subject-level CSP interpretability; raw component order. |
| [`all_subjects_aligned_csp_topomaps.png`](../figures/csp_interpretability/group_level/all_subjects_aligned_csp_topomaps.png) | Subject-level maps after component matching and sign alignment; use alignment tables for the component correspondence. | Group-level CSP interpretability. |
| [`group_mean_csp_topomaps.png`](../figures/csp_interpretability/group_level/group_mean_csp_topomaps.png) | Mean normalized scalp patterns for the aligned group components. | Group-level CSP interpretability. |
| [`group_sd_csp_topomaps.png`](../figures/csp_interpretability/group_level/group_sd_csp_topomaps.png) | Across-subject standard deviation of normalized aligned scalp patterns. | Group-level CSP interpretability. |
| [`pairwise_csp_topography_similarity.png`](../figures/csp_interpretability/group_level/pairwise_csp_topography_similarity.png) | Pairwise absolute correlation between matched subject topographies; values describe topographic similarity, not classification accuracy. | Group-level CSP interpretability. |

## EEGNet

| Figure | Description | Evaluation scope |
|---|---|---|
| [`m4_1_preliminary_training_curves.png`](../figures/eegnet/training/m4_1_preliminary_training_curves.png) | Training and validation loss traces for three preliminary seeds. These curves are separate from the final M4.2 cross-validated benchmark. | Preliminary EEGNet training. |
| [`m4_2_mean_inner_validation_loss_by_epoch.png`](../figures/eegnet/training/m4_2_mean_inner_validation_loss_by_epoch.png) | Mean inner-validation loss across folds by epoch. The number of contributing folds decreases at later epochs, so the tail should not be read as a single fold learning curve. | Final EEGNet M4.2 inner validation. |
| [`pooled_confusion_matrix.png`](../figures/eegnet/evaluation/pooled_confusion_matrix.png) | Row-normalized pooled confusion matrix; each row is normalized within the corresponding true class. The pooled predictions combine nine subjects and five initializations. | Final EEGNet M4.2; nine subjects, five seeds. |
| [`subject_accuracy_by_seed.png`](../figures/eegnet/evaluation/subject_accuracy_by_seed.png) | Accuracy for each subject across the five training initializations. The dashed 70% line is a project target, not a universal model-quality threshold. | Final EEGNet M4.2; nine subjects, five seeds. |

## Model comparison

| Figure | Description | Evaluation scope |
|---|---|---|
| [`within_session_classical_vs_eegnet_accuracy.png`](../figures/model_comparison/within_session_classical_vs_eegnet_accuracy.png) | Group means and between-subject sample SDs are shown with subject-level values. EEGNet subject values average five seeds; classical reference values are rounded to two decimals. | Within-session comparison; nine subjects. |

## Original source renderings

The following original images were replaced in the main gallery by English-labelled derivatives. They are kept unchanged for traceability:

| Original file | English-labelled replacement |
|---|---|
| [`group_accuracy_mean_sd.png`](../figures/_source_original/group_accuracy_mean_sd.png) | [`group_accuracy_mean_sd.png`](../figures/classical_ml/within_session/group/group_accuracy_mean_sd.png) |
| [`subject_accuracy_by_model.png`](../figures/_source_original/subject_accuracy_by_model.png) | [`subject_accuracy_by_model.png`](../figures/classical_ml/within_session/group/subject_accuracy_by_model.png) |
| [`eegnet_confusion_matrix_pooled.png`](../figures/_source_original/eegnet_confusion_matrix_pooled.png) | [`pooled_confusion_matrix.png`](../figures/eegnet/evaluation/pooled_confusion_matrix.png) |
| [`eegnet_subject_accuracy_by_seed.png`](../figures/_source_original/eegnet_subject_accuracy_by_seed.png) | [`subject_accuracy_by_seed.png`](../figures/eegnet/evaluation/subject_accuracy_by_seed.png) |
| [`final_within_session_classical_vs_eegnet_accuracy.png`](../figures/_source_original/final_within_session_classical_vs_eegnet_accuracy.png) | [`within_session_classical_vs_eegnet_accuracy.png`](../figures/model_comparison/within_session_classical_vs_eegnet_accuracy.png) |
