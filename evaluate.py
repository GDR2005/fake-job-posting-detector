#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation: cross-validation, threshold tuning, metrics, plotting
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, accuracy_score,
    average_precision_score, classification_report, f1_score,
    precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from .config import SEED, CV_SPLITS, CV_SCORING
from .model import get_decision_scores


def cross_validate_model(pipe, X, y, n_jobs=1):
    """Run stratified K-fold CV, return mean±std for each metric."""
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED)
    scoring = {m: m for m in CV_SCORING}
    cvres = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs)
    return {
        m: (cvres[f"test_{m}"].mean().round(4), cvres[f"test_{m}"].std().round(4))
        for m in CV_SCORING
    }


def find_best_threshold(pipe, X, y, n_jobs=1):
    """
    Use CV decision_function scores to find threshold maximizing F1 on fraud class.
    Returns (best_threshold, oof_scores).
    """
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED)
    oof_scores = cross_val_predict(
        pipe, X, y, cv=cv, method="decision_function", n_jobs=n_jobs
    )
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