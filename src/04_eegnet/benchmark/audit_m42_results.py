#!/usr/bin/env python3
"""Independent structural/metric audit for a complete M4.2 result folder."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eegnet import EEGNet, count_trainable_parameters
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
EXPECTED_SEEDS = [2026, 2027, 2028, 2029, 2030]
EXPECTED_SUBJECTS = list(range(1, 10))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    root = args.results_dir
    checks = []

    def check(name, passed, detail):
        checks.append((name, bool(passed), str(detail)))
        print(f"{'PASS' if passed else 'FAIL'} | {name} | {detail}")

    required = [
        "experiment_config.json", "run_summary.json", "input_validation.csv", "oof_predictions.csv",
        "subject_seed_metrics.csv", "subject_summary.csv", "seed_group_summary.csv",
        "group_summary.csv", "fold_summary.csv", "training_history.csv",
        "confusion_matrix_mean_normalized.csv", "confusion_matrices_by_seed_long.csv",
    ]
    missing = [name for name in required if not (root / name).is_file()]
    check("Required result files", not missing, f"missing={missing}")
    if missing:
        raise SystemExit("Audit stopped: required files are missing")

    cfg = json.loads((root / "experiment_config.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "run_summary.json").read_text(encoding="utf-8"))
    check("Complete benchmark flag", summary.get("complete_benchmark") is True, summary.get("complete_benchmark"))
    check("Subjects", sorted(summary.get("subjects_completed", [])) == EXPECTED_SUBJECTS, summary.get("subjects_completed"))
    check("Seeds", sorted(summary.get("seeds_completed", [])) == EXPECTED_SEEDS, summary.get("seeds_completed"))
    check("Saved seed protocol", sorted(cfg.get("seeds", [])) == EXPECTED_SEEDS, cfg.get("seeds"))
    check("Model parameter count", cfg.get("model", {}).get("expected_trainable_parameters") == 3420,
          cfg.get("model", {}).get("expected_trainable_parameters"))

    input_validation = pd.read_csv(root / "input_validation.csv")
    check("Input validation for all nine subjects", len(input_validation) == 9 and set(input_validation["subject"].astype(int)) == set(EXPECTED_SUBJECTS),
          f"subjects={sorted(input_validation['subject'].astype(int).tolist())}")
    check("Input tensor dimensions", input_validation["n_epochs"].eq(288).all() and input_validation["n_eeg_channels"].eq(22).all() and input_validation["n_time_samples"].eq(751).all(),
          "288 epochs × 22 EEG channels × 751 samples")

    pred = pd.read_csv(root / "oof_predictions.csv")
    check("Total OOF predictions", len(pred) == 9 * 5 * 288, len(pred))
    pair_sizes = pred.groupby(["subject", "base_seed"]).size()
    check("45 subject-seed pairs × 288 predictions", len(pair_sizes) == 45 and pair_sizes.eq(288).all(),
          f"pairs={len(pair_sizes)}, sizes={sorted(pair_sizes.unique().tolist())}")
    epoch_unique = pred.groupby(["subject", "base_seed"])["epoch_index"].nunique()
    check("One prediction per trial in each subject-seed pair", epoch_unique.eq(288).all(),
          f"min_unique={epoch_unique.min()}, max_unique={epoch_unique.max()}")
    run_counts = pred.groupby(["subject", "base_seed", "run"]).size()
    check("Six runs × 48 trials in every subject-seed pair", len(run_counts) == 45 * 6 and run_counts.eq(48).all(),
          f"run_groups={len(run_counts)}, counts={sorted(run_counts.unique().tolist())}")
    class_counts = pred.groupby(["subject", "base_seed", "y_true"]).size()
    check("72 true trials per class in every subject-seed pair", len(class_counts) == 45 * 4 and class_counts.eq(72).all(),
          f"class_groups={len(class_counts)}, counts={sorted(class_counts.unique().tolist())}")

    prob_cols = [f"prob_{name}" for name in CLASS_NAMES]
    probabilities = pred[prob_cols].to_numpy(dtype=float)
    sums = probabilities.sum(axis=1)
    check("Probabilities finite and normalized", np.isfinite(probabilities).all() and np.allclose(sums, 1.0, atol=1e-4),
          f"max_abs_sum_error={np.max(np.abs(sums - 1.0)):.3g}")
    check("Class labels valid", set(pred["y_true"]).issubset(CLASS_NAMES) and set(pred["y_pred"]).issubset(CLASS_NAMES),
          f"true={sorted(pred['y_true'].unique())}, predicted={sorted(pred['y_pred'].unique())}")

    folds = pd.read_csv(root / "fold_summary.csv")
    outer = folds[folds["outer_fold"].astype(str) != "OOF_TOTAL"].copy()
    fold_counts = outer.groupby(["subject", "base_seed"]).size()
    check("Six outer folds per subject-seed pair", len(fold_counts) == 45 and fold_counts.eq(6).all(),
          f"pairs={len(fold_counts)}, fold_counts={sorted(fold_counts.unique().tolist())}")
    check("48 test trials per outer fold", outer["n_outer_test"].eq(48).all(),
          f"unique={sorted(outer['n_outer_test'].dropna().unique().tolist())}")
    unique_test_runs = outer.groupby(["subject", "base_seed"])["outer_test_run"].nunique()
    check("Each of six runs tested exactly once", len(unique_test_runs) == 45 and unique_test_runs.eq(6).all(),
          f"unique_test_runs={sorted(unique_test_runs.unique().tolist())}")
    if {"n_inner_train", "n_inner_validation", "n_outer_train_refit"}.issubset(outer.columns):
        split_ok = outer["n_inner_train"].eq(192).all() and outer["n_inner_validation"].eq(48).all() and outer["n_outer_train_refit"].eq(240).all()
        check("Run-grouped split sizes (192/48/240)", split_ok, "inner train=192, inner val=48, final outer train=240")
    check("Outer test and inner validation runs differ",
          (outer["outer_test_run"].astype(str) != outer["inner_validation_run"].astype(str)).all(), "run-label comparison")
    if "inner_best_epoch" in outer:
        best_epochs = pd.to_numeric(outer["inner_best_epoch"], errors="coerce")
        check("Inner best epochs valid", best_epochs.notna().all() and best_epochs.ge(1).all(),
              f"min={best_epochs.min()}, max={best_epochs.max()}")

    # Recompute the per-subject/seed metrics directly from raw OOF predictions.
    metric_rows = []
    for (subject, seed), part in pred.groupby(["subject", "base_seed"], sort=True):
        yt = part["y_true_index"].to_numpy(dtype=int)
        yp = part["y_pred_index"].to_numpy(dtype=int)
        metric_rows.append({
            "subject": int(subject), "base_seed": int(seed),
            "accuracy": accuracy_score(yt, yp),
            "balanced_accuracy": balanced_accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, labels=[0, 1, 2, 3], average="macro", zero_division=0),
        })
    recomputed = pd.DataFrame(metric_rows)
    saved = pd.read_csv(root / "subject_seed_metrics.csv")
    merged = recomputed.merge(saved, on=["subject", "base_seed"], suffixes=("_recomputed", "_saved"), validate="one_to_one")
    metric_ok = True
    metric_error = 0.0
    for metric in ["accuracy", "balanced_accuracy", "macro_f1"]:
        err = np.max(np.abs(merged[f"{metric}_recomputed"] - merged[f"{metric}_saved"]))
        metric_error = max(metric_error, float(err))
        metric_ok = metric_ok and bool(np.allclose(merged[f"{metric}_recomputed"], merged[f"{metric}_saved"], atol=1e-12))
    check("Saved subject-seed metrics match recomputation", metric_ok, f"max_abs_error={metric_error:.3g}")

    # Validate presence and shape of normalized confusion matrices.
    cm = pd.read_csv(root / "confusion_matrix_mean_normalized.csv", header=None).to_numpy(dtype=float)
    check("Mean normalized confusion matrix is 4×4", cm.shape == (4, 4), f"shape={cm.shape}")
    check("Confusion matrix rows sum to one", np.allclose(cm.sum(axis=1), 1.0, atol=1e-6),
          f"row_sums={cm.sum(axis=1).round(6).tolist()}")

    hist = pd.read_csv(root / "training_history.csv")
    inner_hist = hist[hist["phase"] == "inner_epoch_selection"]
    check("Inner training history present", len(inner_hist) > 0, f"rows={len(inner_hist)}")
    check("Training and validation losses finite",
          np.isfinite(pd.to_numeric(inner_hist["train_loss"], errors="coerce")).all() and
          np.isfinite(pd.to_numeric(inner_hist["val_loss"], errors="coerce")).all(),
          f"inner_history_rows={len(inner_hist)}")

    comparison_path = root / "within_session_subject_level_comparison.csv"
    group_comparison_path = root / "within_session_group_comparison.csv"
    comparison_files = [comparison_path, group_comparison_path]
    comparison_present = [path.is_file() for path in comparison_files]
    if all(comparison_present):
        comparison = pd.read_csv(comparison_path)
        expected_models = {"Bandpower + LDA", "Bandpower + SVM", "CSP + LDA", "CSP + SVM", "EEGNet"}
        check("Classical + EEGNet comparison contains five models",
              expected_models.issubset(set(comparison["model"])),
              sorted(comparison["model"].unique().tolist()))
        check("Each comparison model covers nine subjects",
              comparison.groupby("model")["subject"].nunique().eq(9).all(),
              comparison.groupby("model")["subject"].nunique().to_dict())
    elif not any(comparison_present):
        check("Optional classical comparison", True,
              "Skipped because no M3 classical reference CSV was supplied.")
    else:
        check("Optional classical comparison files", False,
              f"Only one of the two comparison files exists: {[p.name for p, ok in zip(comparison_files, comparison_present) if ok]}")

    if cfg.get("save_checkpoints", True):
        checkpoint_paths = sorted((root / "checkpoints").rglob("*.pt")) if (root / "checkpoints").exists() else []
        checkpoint_count = len(checkpoint_paths)
        check("270 final fold checkpoints", checkpoint_count == 270, checkpoint_count)
        checkpoint_load_ok = checkpoint_count == 270
        checkpoint_detail = ""
        if checkpoint_load_ok:
            model = EEGNet()
            for ckpt_path in checkpoint_paths:
                try:
                    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    model.load_state_dict(checkpoint["state_dict"], strict=True)
                    state_finite = all(torch.isfinite(t).all().item() for t in checkpoint["state_dict"].values())
                    if not state_finite or count_trainable_parameters(model) != 3420:
                        checkpoint_load_ok = False
                        checkpoint_detail = f"invalid state in {ckpt_path.name}"
                        break
                except Exception as exc:
                    checkpoint_load_ok = False
                    checkpoint_detail = f"{ckpt_path.name}: {exc}"
                    break
        check("All fold checkpoints load into EEGNet", checkpoint_load_ok,
              checkpoint_detail or f"checked={checkpoint_count}")

    passed = sum(1 for _, ok, _ in checks if ok)
    report = {
        "audit": "M4.2 complete result audit",
        "passed_checks": passed,
        "total_checks": len(checks),
        "all_passed": all(ok for _, ok, _ in checks),
        "checks": [{"name": name, "passed": ok, "detail": detail} for name, ok, detail in checks],
    }
    (root / "audit_m4_2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nAudit: {passed}/{len(checks)} checks passed")
    if not report["all_passed"]:
        raise SystemExit("M4.2 result audit FAILED; inspect audit_m4_2_report.json")


if __name__ == "__main__":
    main()
