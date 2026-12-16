#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model definitions: LinearSVC, LogisticRegression, NaiveBayes (with class_weight support)
"""
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

try:
    from .config import MODEL_PARAMS, SELECT_K
    from .features import make_feature_pipeline
except ImportError:
    from config import MODEL_PARAMS, SELECT_K
    from features import make_feature_pipeline


def make_model_pipeline(model_name: str, ngram_max=2, select_k=SELECT_K, class_weight=None):
    """
    Build full pipeline: TF-IDF -> (optional SelectKBest) -> Classifier.
    Supports class_weight for LinearSVC and LogisticRegression.
    Default select_k uses config.SELECT_K (20000) to match training config.
    """
    # Handle Naive Bayes separately (no feature selection for MultinomialNB)
    if model_name == "NaiveBayes":
        from .features import make_tfidf
        clf = MultinomialNB()
        feat_pipe = make_feature_pipeline(ngram_max, select_k=0)  # No chi2 for NB
        steps = list(feat_pipe.steps) + [("clf", clf)]
        return Pipeline(steps)

    if model_name not in MODEL_PARAMS:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(MODEL_PARAMS.keys()) + ['NaiveBayes']}")

    clf_class = {"LinearSVC": LinearSVC, "LogisticRegression": LogisticRegression}[model_name]
    params = MODEL_PARAMS[model_name].copy()
    if class_weight is not None:
        params["class_weight"] = class_weight
    clf = clf_class(**params)

    feat_pipe = make_feature_pipeline(ngram_max, select_k)
    steps = list(feat_pipe.steps) + [("clf", clf)]
    return Pipeline(steps)


def get_decision_scores(pipeline, X):
    """Get decision function scores (higher = more fraud-like).

    For LinearSVC: decision_function
    For LogisticRegression: predict_proba[:, 1] (probability of fraud class)
    For NaiveBayes: predict_proba[:, 1]

    Accepts either a fitted sklearn Pipeline or a dict bundle with key 'pipeline'.
    """
    # Support dict bundles saved by older runs/tools
    if isinstance(pipeline, dict) and "pipeline" in pipeline:
        pipeline = pipeline["pipeline"]

    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "decision_function"):
        return pipeline.decision_function(X)
    elif hasattr(clf, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    else:
        # Fallback
        return pipeline.decision_function(X)