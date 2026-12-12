#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model definitions: LinearSVC & LogisticRegression (no class_weight)
"""
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

from .config import MODEL_PARAMS, SELECT_K
from .features import make_feature_pipeline


def make_model_pipeline(model_name: str, ngram_max=2, select_k=SELECT_K):
    """
    Build full pipeline: TF-IDF -> (optional SelectKBest) -> Classifier.
    No class_weight in any model.
    Default select_k uses config.SELECT_K (20000) to match training config.
    """
    if model_name not in MODEL_PARAMS:
        raise ValueError(f"Unknown model: {model_name}. Choose from {list(MODEL_PARAMS.keys())}")

    clf_class = {"LinearSVC": LinearSVC, "LogisticRegression": LogisticRegression}[model_name]
    clf = clf_class(**MODEL_PARAMS[model_name])

    feat_pipe = make_feature_pipeline(ngram_max, select_k)
    steps = list(feat_pipe.steps) + [("clf", clf)]
    return Pipeline(steps)


def get_decision_scores(pipeline, X):
    """Get decision function scores (higher = more fraud-like)."""
    return pipeline.decision_function(X)