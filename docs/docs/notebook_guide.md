# Notebook guide and workflow map

The seven notebooks are intended to be read and run in project order. Not every notebook produces a scientific performance estimate. In particular, the first two notebooks are exploratory, notebook 4 develops and tests the implementation, notebook 4.1 is an integration smoke test, and notebook 4.2 contains the final EEGNet benchmark.

| Notebook | Role | What it produces / establishes | How to interpret it |
|---|---|---|---|
| `1_dataset_exploration.ipynb` | Initial inspection of Subject 1, `0train`, run `0` | Channel/event inspection, exploratory event epochs, class-wise evoked plots and run-level PSD | One run only (48 trials); its 0–3 s epochs are exploratory, not the final model input epochs |
| `1.2_statistical_descriptive_analysis_subject_1.ipynb` | Subject-1 descriptive statistics and spectral overview | Channel-level descriptive statistics and PSD plots | Exploratory description, not a classifier benchmark |
| `2_preprocessing.ipynb` | Reusable data preparation | Writes/runs `preprocessing.py`; produces full subject/session epochs with metadata | Defines the modelling input: 8–30 Hz, 0.5–3.5 s, 751 samples |
| `3_classical_machine_learning_baselines.ipynb` | Classical ML benchmark and CSP interpretation | Four classical pipelines; within-session LOGO; CSP maps; classical cross-session test | Performance results for four classical models; no cross-subject evaluation |
| `4_eegnet_pytorch.ipynb` | EEGNet implementation and training foundations | Model, tensor adapter, training utilities, synthetic technical checks and a three-fold run-grouped demo | The demo is developmental/technical, not the final nine-subject estimate |
| `4.1_real_smoke_test.ipynb` | Real-data integration smoke test | Runs the EEGNet pipeline on Subject 1 using four runs for training, one for validation and one unused run; default three seeds | Confirms integration with real epochs; not an unbiased benchmark or the final comparison |
| `4.2_eegnet_logo_benchmark.ipynb` | Final EEGNet performance evaluation and audit | Nine-subject, five-seed outer LOGO benchmark with run-based inner epoch selection, final refits and independent audit | Source of the final M4.2 EEGNet results |

## Recommended reading order

1. Read notebooks 1 and 1.2 for context, not model results.
2. Read notebook 2 to understand exactly how the model input is created.
3. Read notebook 3 for the complete classical reference and the separate CSP interpretability analysis.
4. Read notebook 4 for the EEGNet architecture and implementation.
5. Treat notebook 4.1 as an integration check only.
6. Use notebook 4.2 and its archived outputs as the source for the final EEGNet benchmark.

## Source-script mapping

The standalone scripts extracted from the notebooks are organised under `src/`:

| Purpose | Script location |
|---|---|
| Dataset exploration | `src/01_exploration/dataset_exploration.py` |
| Subject-1 descriptive analysis | `src/01_exploration/descriptive_statistics_subject_1.py` |
| Preprocessing | `src/02_preprocessing/preprocessing.py` |
| Classical baselines | `src/03_classical_ml/milestone3_classical_baselines.py` |
| Subject-level CSP/benchmark workflow | `src/03_classical_ml/milestone3_1_csp_subject_comparison.py` |
| Group-level CSP interpretability | `src/03_classical_ml/milestone3_1_2_csp_group_interpretability.py` |
| Classical cross-session evaluation | `src/03_classical_ml/milestone3_final_evaluation.py` |
| Export classical reference table | `src/03_classical_ml/export_classical_reference_table.py` |
| EEGNet model/training utilities | `src/04_eegnet/model_training/` |
| Final CUDA benchmark and audit | `src/04_eegnet/benchmark/` |

There are two `eegnet.py` modules under `src/04_eegnet/`: one for model development and technical validation, and one for the final benchmark interface. They are intentionally kept in separate directories and should not be swapped.
