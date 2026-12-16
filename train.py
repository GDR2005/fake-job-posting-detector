#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main training orchestration
"""
import argparse
import joblib
from pathlib import Path

try:
    from .config import (
        DEFAULT_MODEL, DEFAULT_NGRAM_MAX, DEFAULT_SELECT_K,
        DEFAULT_N_JOBS, SEED, TEST_SIZE, OUTPUT_DIR,
        DEDUP_BY,
    )
    from .data import load_data, train_test_split_stratified, get_group_kfold_splits
    from .model import make_model_pipeline
    from .evaluate import (
        cross_validate_model, find_best_threshold, evaluate_on_test,
        get_top_terms, plot_top_terms, plot_confusion,
        plot_pr_curves, plot_cv_performance, save_metrics,
        bootstrap_confidence_intervals, compare_models, find_threshold_by_precision,
    )
except ImportError:
    from config import (
        DEFAULT_MODEL, DEFAULT_NGRAM_MAX, DEFAULT_SELECT_K,
        DEFAULT_N_JOBS, SEED, TEST_SIZE, OUTPUT_DIR,
        DEDUP_BY,
    )
    from data import load_data, train_test_split_stratified, get_group_kfold_splits
    from model import make_model_pipeline
    from evaluate import (
        cross_validate_model, find_best_threshold, evaluate_on_test,
        get_top_terms, plot_top_terms, plot_confusion,
        plot_pr_curves, plot_cv_performance, save_metrics,
        bootstrap_confidence_intervals, compare_models, find_threshold_by_precision,
    )
from sklearn.metrics import classification_report


def main():
    ap = argparse.ArgumentParser(description="Train fake job posting detector")
    ap.add_argument("--data", default="cleaned_jobs.csv", help="Path to CSV data")
    ap.add_argument("--out", default=str(OUTPUT_DIR), help="Output directory")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    choices=["LinearSVC", "LogisticRegression", "NaiveBayes", "all"],
                    help="Model to train (or 'all' to compare)")
    ap.add_argument("--select-k", type=int, default=DEFAULT_SELECT_K,
                    help="Number of features to select with chi2 (0 = disabled)")
    ap.add_argument("--ngram-max", type=int, default=DEFAULT_NGRAM_MAX,
                    choices=[1, 2], help="Max n-gram length (1 or 2)")
    ap.add_argument("--n-jobs", type=int, default=DEFAULT_N_JOBS,
                    help="Parallel jobs for CV")
    ap.add_argument("--class-weight", choices=[None, "balanced"], default=None,
                    help="Class weight for LinearSVC/LogisticRegression")
    ap.add_argument("--no-dedup", action="store_true",
                    help="Disable near-duplicate removal")
    ap.add_argument("--group-col", default=DEDUP_BY,
                    help="Column to use for group-based splitting (e.g., company_profile)")
    ap.add_argument("--min-precision", type=float, default=None,
                    help="Set threshold to achieve minimum precision (e.g., 0.9)")
    ap.add_argument("--bootstrap", action="store_true",
                    help="Compute bootstrap confidence intervals")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) Load & split data
    df = load_data(args.data, deduplicate=not args.no_dedup)

    # Use group-based split if column exists
    group_col = args.group_col if args.group_col in df.columns else None
    if group_col:
        print(f"[split] Using GroupKFold by '{group_col}' to prevent leakage")

    X_tr, X_te, y_tr, y_te = train_test_split_stratified(
        df, test_size=TEST_SIZE, random_state=SEED, group_col=group_col
    )
    print(f"[split] train={len(X_tr)} (fraud={y_tr.sum()}) | "
          f"test={len(X_te)} (fraud={y_te.sum()})")

    models_to_train = (["LinearSVC", "LogisticRegression", "NaiveBayes"]
                       if args.model == "all" else [args.model])

    all_results = {}
    all_summaries = {}

    for model_name in models_to_train:
        print(f"\n===== {model_name} =====")

        # 2) Build model pipeline
        pipe = make_model_pipeline(model_name, args.ngram_max, args.select_k,
                                   class_weight=args.class_weight)

        # 3) Cross-validation on training set with GroupKFold
        cv_splits = get_group_kfold_splits(df.loc[y_tr.index] if group_col else None,
                                            n_splits=5, group_col=group_col)
        # For cross_validate_model, we need to adapt - use the new function
        from sklearn.model_selection import cross_validate
        cv = cv_splits if cv_splits else None
        scoring = {m: m for m in ["accuracy", "precision", "recall", "f1", "average_precision"]}
        if cv:
            cvres = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=args.n_jobs)
        else:
            cvres = cross_validate(pipe, X_tr, y_tr, cv=5, scoring=scoring, n_jobs=args.n_jobs)

        cv_summary = {
            m: (cvres[f"test_{m}"].mean().round(4), cvres[f"test_{m}"].std().round(4))
            for m in scoring
        }
        print("[CV 5-fold]", {k: f"{m:.3f}±{s:.3f}" for k, (m, s) in cv_summary.items()})

        # 4) Find best threshold from CV scores
        best_th, _ = find_best_threshold(pipe, X_tr, y_tr, n_jobs=args.n_jobs)

        # Override threshold to meet minimum precision if requested
        if args.min_precision is not None:
            # Need OOF scores for precision threshold
            from sklearn.model_selection import cross_val_predict
            if cv:
                oof_scores = cross_val_predict(pipe, X_tr, y_tr, cv=cv,
                                                method="decision_function", n_jobs=args.n_jobs)
            else:
                oof_scores = cross_val_predict(pipe, X_tr, y_tr, cv=5,
                                                method="decision_function", n_jobs=args.n_jobs)
            best_th = find_threshold_by_precision(y_tr, oof_scores, args.min_precision)
            print(f"[threshold] Adjusted for min_precision={args.min_precision}: {best_th:.4f}")

        # 5) Final fit & test evaluation
        pipe.fit(X_tr, y_tr)
        test_results = evaluate_on_test(pipe, X_te, y_te, best_th)

        print("[TEST default thr=0]\n",
              classification_report(y_te, test_results["pred_default"],
                                    target_names=["legit", "fraud"], digits=3))
        print(f"[TEST tuned thr={best_th:.3f}]\n",
              classification_report(y_te, test_results["pred_tuned"],
                                    target_names=["legit", "fraud"], digits=3))

        # Bootstrap confidence intervals
        if args.bootstrap:
            print("\n[bootstrap] Computing confidence intervals...")
            bs_ci = bootstrap_confidence_intervals(
                y_te, test_results["pred_tuned"], test_results["scores"],
                n_iter=1000, confidence=0.95
            )
            print("Bootstrap 95% CI:")
            for metric, vals in bs_ci.items():
                print(f"  {metric}: {vals['mean']:.4f} [{vals['lower']:.4f}, {vals['upper']:.4f}]")

        # 6) Top terms
        terms = get_top_terms(pipe)
        plot_top_terms(terms, model_name, out / f"top_terms_{model_name}.png")

        # 7) Confusion matrices
        plot_confusion(y_te, test_results["pred_default"], test_results["pred_tuned"],
                       model_name, out / f"confusion_{model_name}.png")

        # 8) PR curve & CV performance plots
        plot_pr_curves({model_name: test_results}, y_te, out / f"pr_curve_test_{model_name}.png")
        cv_summary_for_plot = {model_name: {"cv_mean_std": {k: [float(m), float(s)] for k, (m, s) in cv_summary.items()}}}
        plot_cv_performance(cv_summary_for_plot, out / f"cv_performance_{model_name}.png")

        # 9) Build summary dict
        summary = {
            model_name: {
                "cv_mean_std": {k: [float(m), float(s)] for k, (m, s) in cv_summary.items()},
                "test_default_threshold": test_results["test_default_threshold"],
                "test_tuned_threshold": {**test_results["test_tuned_threshold"], "threshold": best_th},
                "test_pr_auc": test_results["test_pr_auc"],
                "top_terms": {k: [(w, float(c)) for w, c in v] for k, v in terms.items()},
            }
        }
        if args.bootstrap:
            summary[model_name]["bootstrap_ci"] = bs_ci

        # Save model & metrics
        pipe.threshold_ = float(best_th)
        joblib.dump(pipe, out / f"{model_name}_pipeline.joblib")

        all_results[model_name] = test_results
        all_summaries.update(summary)

    # If comparing all models, also save comparison plots
    if args.model == "all":
        plot_pr_curves(all_results, y_te, out / "pr_curve_test_comparison.png")
        plot_cv_performance({k: {"cv_mean_std": v[k]["cv_mean_std"] for k in v}
                             for k, v in all_summaries.items()},
                            out / "cv_performance_comparison.png")

        # Save combined metrics
        save_metrics(all_summaries, out / "metrics_comparison.json")
        print(f"\nComparison metrics saved to: {out / 'metrics_comparison.json'}")

    # Save default metrics (for backward compatibility)
    save_metrics(all_summaries, out / "metrics.json")
    print(f"\nSaved outputs to: {out.resolve()}")

    return all_results, all_summaries


if __name__ == "__main__":
    main()