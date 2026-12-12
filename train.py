#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main training orchestration
"""
import argparse
import joblib
from pathlib import Path

from .config import (
    DEFAULT_MODEL, DEFAULT_NGRAM_MAX, DEFAULT_SELECT_K,
    DEFAULT_N_JOBS, SEED, TEST_SIZE, OUTPUT_DIR,
)
from .data import load_data, train_test_split_stratified
from .model import make_model_pipeline
from .evaluate import (
    cross_validate_model, find_best_threshold, evaluate_on_test,
    get_top_terms, plot_top_terms, plot_confusion,
    plot_pr_curves, plot_cv_performance, save_metrics,
)
from sklearn.metrics import classification_report


def main():
    ap = argparse.ArgumentParser(description="Train fake job posting detector")
    ap.add_argument("--data", default="cleaned_jobs.csv", help="Path to CSV data")
    ap.add_argument("--out", default=str(OUTPUT_DIR), help="Output directory")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    choices=["LinearSVC", "LogisticRegression"],
                    help="Model to train")
    ap.add_argument("--select-k", type=int, default=DEFAULT_SELECT_K,
                    help="Number of features to select with chi2 (0 = disabled)")
    ap.add_argument("--ngram-max", type=int, default=DEFAULT_NGRAM_MAX,
                    choices=[1, 2], help="Max n-gram length (1 or 2)")
    ap.add_argument("--n-jobs", type=int, default=DEFAULT_N_JOBS,
                    help="Parallel jobs for CV")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) Load & split data
    df = load_data(args.data)
    X_tr, X_te, y_tr, y_te = train_test_split_stratified(
        df, test_size=TEST_SIZE, random_state=SEED
    )
    print(f"[split] train={len(X_tr)} (fraud={y_tr.sum()}) | "
          f"test={len(X_te)} (fraud={y_te.sum()})")

    # 2) Build model pipeline
    pipe = make_model_pipeline(args.model, args.ngram_max, args.select_k)

    # 3) Cross-validation on training set
    print(f"\n===== {args.model} =====")
    cv_summary = cross_validate_model(pipe, X_tr, y_tr, n_jobs=args.n_jobs)
    print("[CV 5-fold]", {k: f"{m:.3f}±{s:.3f}" for k, (m, s) in cv_summary.items()})

    # 4) Find best threshold from CV scores
    best_th, _ = find_best_threshold(pipe, X_tr, y_tr, n_jobs=args.n_jobs)

    # 5) Final fit & test evaluation
    pipe.fit(X_tr, y_tr)
    test_results = evaluate_on_test(pipe, X_te, y_te, best_th)

    print("[TEST default thr=0]\n",
          classification_report(y_te, test_results["pred_default"],
                                target_names=["legit", "fraud"], digits=3))
    print(f"[TEST tuned thr={best_th:.3f}]\n",
          classification_report(y_te, test_results["pred_tuned"],
                                target_names=["legit", "fraud"], digits=3))

    # 6) Top terms
    terms = get_top_terms(pipe)
    plot_top_terms(terms, args.model, out / f"top_terms_{args.model}.png")

    # 7) Confusion matrices
    plot_confusion(y_te, test_results["pred_default"], test_results["pred_tuned"],
                   args.model, out / f"confusion_{args.model}.png")

    # 8) PR curve & CV performance plots (promised in README)
    plot_pr_curves({args.model: test_results}, y_te, out / f"pr_curve_test.png")
    cv_summary_for_plot = {args.model: {"cv_mean_std": {k: [float(m), float(s)] for k, (m, s) in cv_summary.items()}}}
    plot_cv_performance(cv_summary_for_plot, out / "cv_performance.png")

    # 9) Build summary dict
    summary = {
        args.model: {
            "cv_mean_std": {k: [float(m), float(s)] for k, (m, s) in cv_summary.items()},
            "test_default_threshold": test_results["test_default_threshold"],
            "test_tuned_threshold": test_results["test_tuned_threshold"],
            "test_pr_auc": test_results["test_pr_auc"],
            "top_terms": {k: [(w, float(c)) for w, c in v] for k, v in terms.items()},
        }
    }

    # 9) Save model & metrics
    # Save threshold with the pipeline for consistent inference
    pipe.threshold_ = float(best_th)
    joblib.dump(pipe, out / f"{args.model}_pipeline.joblib")
    save_metrics(summary, out / "metrics.json")
    print(f"\nSaved outputs to: {out.resolve()}")

    return pipe, summary


if __name__ == "__main__":
    main()