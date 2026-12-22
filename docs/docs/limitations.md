# Limitations and interpretation boundaries

## Dataset and sample size

- The project uses one public motor-imagery dataset with nine subjects and four classes.
- Findings are not automatically transferable to other EEG systems, populations, tasks or datasets.
- Nine subjects provide a limited basis for population-level claims. Reported group means and SDs are descriptive.

## Generalization

### Within-session

The main evaluation tests held-out runs from the same subject and session. It does not test transfer to previously unseen subjects.

### Cross-session

The classical models have a `0train` → `1test` evaluation. EEGNet does not. Therefore the project cannot claim that EEGNet outperforms classical models across sessions.

### Real-time use

The preprocessing chain uses offline, zero-phase FIR filtering and precomputed epochs. The project does not implement or validate a causal real-time pipeline.

## Evaluation and statistical inference

- No paired significance test, bootstrap confidence interval or inferential model comparison was performed.
- The SD across subjects is not a confidence interval.
- Six outer LOGO folds within a subject have overlapping training data and are not independent samples.
- EEGNet's five seeds are repeated initialisations on the same data, not additional participants.
- The pooled EEGNet confusion matrix includes repeated predictions for each underlying trial across five seeds.

## Unusually narrow EEGNet subject spread

The archived EEGNet results have a between-subject SD of approximately 0.87 pp, much narrower than the classical-model SDs. Individual EEGNet outer-fold performance still varies (SD approximately 7.20 pp over 270 folds), and seed variation within subjects averages approximately 1.95 pp.

The independent audit verifies prediction counts, fold/run structure, metric recomputation, probability validity and checkpoint loading. It does not establish that every potential source of leakage, label association or historical pipeline issue is excluded. The unusually narrow subject-level spread should be treated as an interpretation flag. Further diagnostic work could include shuffled-label controls, a majority-class/simple baseline sanity check and a complete review of the raw-to-epoch-to-split data path.

## Fixed model configurations

- The classical algorithms use fixed project settings; the project does not conduct an exhaustive hyperparameter search for each model family.
- EEGNet hyperparameters and the preprocessing window/band are fixed rather than selected through a broad ablation study.
- The model comparison is descriptive and reflects this dataset, preprocessing and evaluation setup only.

## CSP and CNN interpretation

CSP spatial patterns and EEGNet convolutional weights are model-derived sensor-space representations. They are not direct reconstructions of cortical sources, anatomical localisation or clinical evidence. The group CSP pattern alignment is exploratory and depends on matching component order and sign across subjects.

## Provenance and reproducibility

The archived M4.2 input-validation records lack preprocessing-sidecar paths and hashes for the nine FIF inputs. The raw FIF files are not included. The exact source identity of the historical benchmark run cannot be proven from the supplied source snapshot and checkpoint details. Some historical software versions are also missing. The package supports an evidence-based reconstruction of the workflow, but not a claim of guaranteed bit-for-bit reproduction.

## Not a clinical product

This is an educational and software engineering project. It is not a medical diagnostic tool, a clinically validated BCI, a treatment aid or a validated real-time system.
