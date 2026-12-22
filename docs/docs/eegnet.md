# EEGNet implementation and evaluation

## Role in the project

Milestone 4 adds a compact convolutional neural network based on EEGNet, implemented in PyTorch. The design follows the EEGNet-8,2 family introduced by Lawhern et al. (2018), adapted to the project's four-class input format.

## Input contract

The preprocessed epoch contains 22 EEG channels and 751 samples. The input adapter converts MNE values from volts to microvolts and provides the CNN tensor shape:

```text
(batch, 1, 22, 751)
```

The class order is `left_hand`, `right_hand`, `feet`, `tongue`, encoded as indices 0–3. Run identifiers are retained for grouped splitting.

## Model configuration

| Component / parameter | Value |
|---|---:|
| Temporal filters (`F1`) | 8 |
| Depth multiplier (`D`) | 2 |
| Separable filters (`F2`) | 16 |
| Temporal kernel | 125 samples (0.5 s at 250 Hz) |
| Spatial convolution | 22 EEG channels |
| Separable depthwise temporal kernel | 16 samples |
| Average-pooling factors | 4, then 8 |
| Dropout | 0.5 |
| Spatial max-norm | 1.0 |
| Classifier max-norm | 0.25 |
| Output | 4 class logits |
| Trainable parameters | 3,420 |

The parameter count is recorded in the M4.2 run configuration and confirmed by the checkpoint audit. The detailed architectural settings are also present in the reviewed benchmark source snapshot; see the provenance caveat in [Reproducibility and provenance](reproducibility_and_provenance.md).

## Training configuration for M4.2

| Setting | Value |
|---|---:|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | CrossEntropyLoss |
| Batch size | 32 |
| Maximum epochs | 300 |
| Early-stopping patience | 30 |
| Minimum validation-loss improvement | 0.0001 |
| Gradient clipping | 1.0 |
| Dropout | 0.5 |
| Base seeds | 2026–2030 |

The historical M4.2 `experiment_config.json` did not store all training parameters. These settings are transcribed from the reviewed benchmark source snapshot and are therefore documented as reconstructed configuration, not as all being directly recorded in the original run config.

## M4.2 outer/inner evaluation

For each subject and seed, the outer evaluation leaves out one of the six `0train` runs:

1. Outer test: one untouched run (48 trials).
2. Outer training partition: the remaining five runs (240 trials).
3. Inner validation: the next run in the ordered run list after the outer test run, wrapping cyclically (48 trials).
4. Inner training: the other four runs (192 trials).
5. Early stopping on the inner validation run selects the best epoch count.
6. The inner model is discarded. A freshly initialised model is fitted on all 240 outer-training trials for the selected number of epochs.
7. The outer test run is predicted only after the final refit.

Across 9 subjects × 5 seeds × 6 outer folds, the recorded workflow contains:

- **270 outer-fold evaluations**;
- **270 inner early-stopping model fits**;
- **270 final refit model fits**;
- **540 model-fitting runs in total**;
- **270 final-fold checkpoints**;
- **45 subject/seed groups**;
- **12,960 out-of-fold prediction rows** (9 × 5 × 288).

The distinction between 270 final checkpoints and 540 fitting runs matters: the checkpoint archive stores the final refit model for each outer fold, not the inner early-stopping model.

## M4.1 smoke test versus M4.2 benchmark

Notebook 4.1 is a technical real-data integration test on Subject 1. It uses four runs for training, one for validation-based early stopping and one run left unused; the default run uses three seeds. It checks that real preprocessed epochs can pass through the pipeline, but it is not a final performance estimate.

Notebook 4.2 is the final nine-subject EEGNet benchmark. Notebook 4 also contains synthetic technical checks and an exploratory three-fold run-grouped training demonstration. Neither should be presented as the final benchmark.

## Final M4.2 results

The aggregation first computes a metric for each subject and seed, averages the five seeds within each subject, and then computes the mean and sample SD across the nine subject means.

| Metric | Mean across subjects | SD between subjects |
|---|---:|---:|
| Accuracy | 70.33% | 0.87 pp |
| Balanced accuracy | 70.33% | 0.87 pp |
| Macro-F1 | 69.64% | 0.89 pp |

The mean within-subject seed SD is 1.95 pp for accuracy and 2.10 pp for macro-F1. Seven of the nine subject-level mean accuracies are at least 70%; subjects 2 and 4 are below the project's 70% reference target.

## Class-wise pooled predictions

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Left hand | 80.91% | 62.78% | 70.70% |
| Right hand | 68.69% | 90.31% | 78.03% |
| Feet | 61.27% | 50.43% | 55.32% |
| Tongue | 71.64% | 77.81% | 74.60% |

The class-level table and pooled confusion matrix combine five seed predictions for each underlying trial across nine subjects. Each class has 3,240 prediction records (9 × 5 × 72). These are repeated model predictions, not 3,240 independent EEG recordings per class.

## Training observations

Across the 270 inner fits, the selected epoch count averaged approximately 145 (range 37–299). Ten inner fits stopped at the 300-epoch cap rather than by patience. The mean validation-loss plot aggregates fold histories; fewer folds contribute to later epochs because some runs stop earlier. It should not be interpreted as one representative training trajectory.

## Audit result

The saved M4.2 audit reports 12,960 predictions, 45 complete subject/seed groups, six folds per group, no duplicate subject/seed/epoch prediction keys, balanced class support, finite probabilities, metric recomputation differences around numerical precision, and 270 of 270 final checkpoints loading successfully with finite weights. This verifies consistency of the stored artifacts, not every aspect of the scientific validity of the historical pipeline.

## Related files

- Notebook: `notebooks/4_eegnet_pytorch.ipynb`, `notebooks/4.1_real_smoke_test.ipynb`, `notebooks/4.2_eegnet_logo_benchmark.ipynb`
- Implementation and benchmark scripts: `src/04_eegnet/`
- Final metrics: `results/tables/eegnet/headline/`
- Fold and history tables: `results/tables/eegnet/details/`
- Audit: `results/metadata/audit/m4_2_final_audit.json`
- [Results and comparison](results_and_comparison.md)
