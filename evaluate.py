#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation: cross-validation, threshold tuning, metrics, plotting
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, accuracy_score,
    average_precision_score, classification_report, f1_score,
    precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, cross_validate,
    GridSearchCV, GroupKFold
)
from sklearn.naive_bayes import MultinomialNB

try:
    from .config import (
        SEED, CV_SPLITS, CV_SCORING,
        BOOTSTRAP_N_ITER, BOOTSTRAP_CONFIDENCE, PARAM_GRID,
    )
    from .model import get_decision_scores
except ImportError:
    from config import (
        SEED, CV_SPLITS, CV_SCORING,
        BOOTSTRAP_N_ITER, BOOTSTRAP_CONFIDENCE, PARAM_GRID,
    )
    from model import get_decision_scores


def cross_validate_model(pipe, X, y, n_jobs=1):
    """Run stratified K-fold CV, return mean±std for each metric."""
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED)
    scoring = {m: m for m in CV_SCORING}
    cvres = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs)
    return {
        m: (cvres[f"test_{m}"].mean().round(4), cvres[f"test_{m}"].std().round(4))
        for m in CV_SCORING
    }


def get_oof_scores(pipe, X, y, cv=None, n_jobs=1):
    """Out-of-fold fraud scores for any classifier in the pipeline.

    Uses ``decision_function`` when available (LinearSVC, LogisticRegression)
    and falls back to ``predict_proba[:, 1]`` (NaiveBayes).
    """
    if cv is None:
        cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED)
    clf = pipe.named_steps["clf"] if hasattr(pipe, "named_steps") else pipe
    if hasattr(clf, "decision_function"):
        return cross_val_predict(pipe, X, y, cv=cv, method="decision_function", n_jobs=n_jobs)
    if hasattr(clf, "predict_proba"):
        return cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=n_jobs)[:, 1]
    raise TypeError(f"Cannot score model {type(clf).__name__}: no decision_function/predict_proba")


def find_best_threshold(pipe, X, y, cv=None, n_jobs=1):
    """Find the threshold maximizing F1 on the fraud class from OOF scores.

    Returns (best_threshold, oof_scores). Pass ``cv`` to reuse the same folds
    used for cross-validation (e.g. GroupKFold splits from train.py).
    """
    oof_scores = get_oof_scores(pipe, X, y, cv=cv, n_jobs=n_jobs)
    p, r, th = precision_recall_curve(y, oof_scores)
    f1s = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    best_th = float(th[np.argmax(f1s)])
    return best_th, oof_scores


def compute_metrics(y_true, y_pred):
    """Standard classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }


def evaluate_on_test(pipe, X_test, y_test, best_th):
    """Evaluate with default (0) and tuned threshold."""
    scores = get_decision_scores(pipe, X_test)
    pred_default = (scores > 0).astype(int)
    pred_tuned = (scores > best_th).astype(int)

    return {
        "test_default_threshold": compute_metrics(y_test, pred_default),
        "test_tuned_threshold": {**compute_metrics(y_test, pred_tuned), "threshold": best_th},
        "test_pr_auc": float(average_precision_score(y_test, scores)),
        "scores": scores,
        "pred_default": pred_default,
        "pred_tuned": pred_tuned,
    }


def get_top_terms(pipe, k=20):
    """Extract top k positive/negative coefficients with feature names.

    For legit (class 0): most negative coefficients first (strongest legit indicators)
    For fraud (class 1): most positive coefficients first (strongest fraud indicators)
    """
    try:
        from .features import get_feature_names
    except ImportError:
        from features import get_feature_names
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    names = np.array(get_feature_names(pipe))
    coef = clf.coef_.ravel()
    order = np.argsort(coef)
    # legit(0): strongest negative coefs first (order[:k] is already most negative to least)
    # fraud(1): strongest positive coefs first (order[-k:] is least positive to most, so reverse)
    return {
        "legit(0)": list(zip(names[order[:k]], coef[order[:k]].round(3))),
        "fraud(1)": list(zip(names[order[-k:]][::-1], coef[order[-k:]][::-1].round(3))),
    }


def plot_top_terms(terms, model_name, out_path):
    """Bar plot of most discriminative terms."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    for ax, (cls, color) in zip(axes, [("legit(0)", "#2a9d8f"), ("fraud(1)", "#e63946")]):
        words, w = zip(*terms[cls])
        ax.barh(range(len(words)), np.abs(w), color=color)
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words)
        ax.invert_yaxis()
        ax.set_title(f"Top terms: {cls}")
        ax.set_xlabel("|coefficient|")
    fig.suptitle(f"{model_name} - most discriminative terms")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, pred_default, pred_tuned, model_name, out_path):
    """Confusion matrices for default and tuned thresholds."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, pred, ttl in zip(axes, [pred_default, pred_tuned],
                             ["default threshold (0)", f"tuned threshold"]):
        ConfusionMatrixDisplay.from_predictions(
            y_true, pred, display_labels=["legit", "fraud"], ax=ax, colorbar=False
        )
        ax.set_title(f"{model_name}\n{ttl}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pr_curves(results, y_test, out_path):
    """Precision-Recall curves for all models on test set."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, res in results.items():
        PrecisionRecallDisplay.from_predictions(
            y_test, res["scores"], name=name, ax=ax
        )
    ax.axhline(y_test.mean(), ls="--", c="gray", label=f"baseline ({y_test.mean():.3f})")
    ax.set_title("Precision-Recall curve (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cv_performance(summary, out_path):
    """Bar chart of CV metrics with error bars."""
    metrics_list = ["precision", "recall", "f1", "average_precision"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.38
    for i, (name, res) in enumerate(summary.items()):
        means = [res["cv_mean_std"][m][0] for m in metrics_list]
        stds = [res["cv_mean_std"][m][1] for m in metrics_list]
        ax.bar(np.arange(len(metrics_list)) + i * width, means, width,
               yerr=stds, capsize=4, label=name)
    ax.set_xticks(np.arange(len(metrics_list)) + width / 2)
    ax.set_xticklabels(metrics_list)
    ax.set_ylim(0, 1.05)
    ax.set_title("5-fold CV performance (fraud class, train set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_metrics(summary, out_path):
    """Save metrics JSON."""
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))


def bootstrap_confidence_intervals(y_true, y_pred, y_scores, n_iter=1000, confidence=0.95):
    """
    Compute bootstrap confidence intervals for metrics.
    Returns dict with (mean, lower, upper) for each metric.
    """
    np.random.seed(SEED)
    n = len(y_true)
    metrics = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "pr_auc": [],
    }

    for _ in range(n_iter):
        idx = np.random.choice(n, n, replace=True)
        yt = y_true[idx]
        yp = y_pred[idx]
        ys = y_scores[idx]

        # Skip if no positive samples in bootstrap sample
        if yt.sum() == 0:
            continue

        metrics["accuracy"].append(accuracy_score(yt, yp))
        metrics["precision"].append(precision_score(yt, yp, zero_division=0))
        metrics["recall"].append(recall_score(yt, yp))
        metrics["f1"].append(f1_score(yt, yp))
        metrics["pr_auc"].append(average_precision_score(yt, ys))

    alpha = (1 - confidence) / 2
    result = {}
    for metric, values in metrics.items():
        if values:
            arr = np.array(values)
            result[metric] = {
                "mean": float(arr.mean()),
                "lower": float(np.percentile(arr, alpha * 100)),
                "upper": float(np.percentile(arr, (1 - alpha) * 100)),
                "std": float(arr.std()),
            }
        else:
            result[metric] = {"mean": 0, "lower": 0, "upper": 0, "std": 0}

    return result


def find_threshold_by_precision(y_true, y_scores, min_precision=0.9):
    """
    Find threshold that achieves at least min_precision on fraud class.
    Returns highest threshold meeting precision requirement.
    """
    p, r, th = precision_recall_curve(y_true, y_scores)
    valid = p[:-1] >= min_precision
    if not valid.any():
        return 0.0  # fallback
    # Return highest threshold that meets precision requirement
    best_idx = np.where(valid)[0][-1]
    return float(th[best_idx])


def compare_models(X, y, models=None, cv_splits=5, n_jobs=1, group_col=None):
    """Compare models with hyperparameter tuning over shared CV folds.

    Returns a dict of fitted pipelines, best params, CV F1 and thresholds.
    ``group_col`` is only used when the column is present in the inputs.
    """
    try:
        from .model import make_model_pipeline
        from .data import get_group_kfold_splits
        from .features import make_tfidf as build_tfidf
    except ImportError:
        from model import make_model_pipeline
        from data import get_group_kfold_splits
        from features import make_tfidf as build_tfidf

    if models is None:
        models = ["LinearSVC", "LogisticRegression", "NaiveBayes"]

    frame = pd.DataFrame({"text": list(X), TARGET: list(y)})
    if group_col is not None and group_col not in frame.columns:
        group_col = None
    cv = list(get_group_kfold_splits(frame, n_splits=cv_splits, group_col=group_col))

    results = {}

    for model_name in models:
        print(f"\n=== Comparing {model_name} ===")

        if model_name == "NaiveBayes":
            # Naive Bayes needs different pipeline (no feature selection for MultinomialNB)
            base_pipe = Pipeline([
                ("tfidf", build_tfidf(2)),
                ("clf", MultinomialNB())
            ])
            param_grid = {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "tfidf__min_df": [2, 3, 5],
                "tfidf__max_df": [0.85, 0.9, 0.95],
                "clf__alpha": [0.01, 0.1, 1.0],
            }
        else:
            base_pipe = make_model_pipeline(model_name, select_k=20000)
            param_grid = PARAM_GRID.get(model_name, {})

        if param_grid:
            gs = GridSearchCV(
                base_pipe, param_grid, cv=cv,
                scoring="f1", n_jobs=n_jobs, verbose=0
            )
            gs.fit(X, y)
            best_pipe = gs.best_estimator_
            best_params = gs.best_params_
            cv_scores = gs.cv_results_["mean_test_score"][gs.best_index_]
            print(f"  Best params: {best_params}")
            print(f"  Best CV F1: {cv_scores:.4f}")
        else:
            # No tuning, just CV
            cv_obj = list(cv)
            from sklearn.model_selection import cross_val_score
            scores = cross_val_score(base_pipe, X, y, cv=cv_obj, scoring="f1", n_jobs=n_jobs)
            best_pipe = base_pipe.fit(X, y)
            best_params = {}
            cv_scores = scores.mean()
            print(f"  CV F1: {cv_scores:.4f} ± {scores.std():.4f}")

        # Final fit
        best_pipe.fit(X, y)

        # Find best threshold on the same folds (handles NB without decision_function)
        best_th, _ = find_best_threshold(best_pipe, X, y, cv=cv, n_jobs=n_jobs)
        best_pipe.threshold_ = best_th

        results[model_name] = {
            "pipeline": best_pipe,
            "best_params": best_params,
            "cv_f1": float(cv_scores),
            "best_threshold": best_th,
        }

    return results


def make_tfidf(ngram_max=2):
    """Create TF-IDF vectorizer (imported from features to avoid circular import)."""
    from .features import make_tfidf as _make_tfidf
    return _make_tfidf(ngram_max)