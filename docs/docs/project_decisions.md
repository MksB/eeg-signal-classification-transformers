# Project scope and decisions

## Final scope

The completed project includes milestones 1–4:

1. Dataset exploration and descriptive analysis.
2. EEG preprocessing and epoch export.
3. Classical ML baselines, within-session and cross-session evaluation, and CSP interpretability.
4. PyTorch EEGNet implementation, technical validation, a real-data smoke test, and the final within-session benchmark.

## EEGConformer / Transformer not included

An EEGConformer/Transformer extension was considered but intentionally excluded from the final release. The existing milestones already provide a full workflow from data preparation to classical and deep-learning evaluation. The project scope therefore prioritises consolidation, transparent reporting, reproducible code organisation and clear documentation rather than adding another model family.

## Existing results are preserved

The final documentation and repository-organisation work does not silently alter trained-model predictions or the archived benchmark outputs. Any corrected presentation values must be traceable to an existing CSV or JSON result file. Original source renderings are retained in `results/figures/_source_original/` where an English-labelled figure derivative was prepared.

## Evaluation commitments

- Keep classical within-session LOGO and classical cross-session results separate.
- Keep the final EEGNet M4.2 benchmark separate from the M4.1 smoke test and the exploratory grouped-training demo.
- Compare EEGNet and classical methods directly only under the within-session protocol.
- Aggregate EEGNet seed results within each subject before computing group summaries.
- Report between-subject variability separately from seed variability.
- Do not interpret descriptive differences as statistical significance.

## 70% reference target

The project uses 70% as an internal, project-specific reference target for the group mean. EEGNet reaches 70.33%, only 0.33 pp above the target; seven of nine subject means are at least 70%. The target is not a universal model-quality standard and does not mean every subject meets the threshold.

## Work intentionally not performed

The final release does not add:

- an EEGConformer/Transformer model;
- EEGNet cross-session evaluation;
- cross-subject generalization;
- a real-time BCI demonstrator;
- exhaustive hyperparameter optimisation or broad architecture ablations;
- inferential significance testing.

The unusually narrow EEGNet between-subject spread is documented as a caveat and a candidate for later diagnostic analysis; it is not silently resolved by changing or recomputing the existing result set.

## Suggested repository maintenance policy

Keep notebooks, standalone source scripts, results and technical documentation in separate top-level areas. Avoid committing raw EEG data or large checkpoints unless the repository's data and licensing policy explicitly permits it. When generated outputs are updated, regenerate their manifests and document the code/configuration used.
