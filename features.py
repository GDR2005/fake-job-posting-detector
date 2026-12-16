#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feature extraction: TF-IDF + optional Chi2 feature selection
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline

try:
    from .config import TFIDF_PARAMS, SELECT_K
except ImportError:
    from config import TFIDF_PARAMS, SELECT_K


def make_tfidf(ngram_max=2):
    """Create TF-IDF vectorizer with configurable ngram range."""
    params = TFIDF_PARAMS.copy()
    params["ngram_range"] = (1, ngram_max)
    return TfidfVectorizer(**params)


def make_feature_pipeline(ngram_max=2, select_k=SELECT_K):
    """
    Build a pipeline: TF-IDF -> (optional) SelectKBest(chi2).
    select_k=0 disables feature selection.
    """
    steps = [("tfidf", make_tfidf(ngram_max))]
    if select_k and select_k > 0:
        steps.append(("select", SelectKBest(chi2, k=select_k)))
    return Pipeline(steps)


def get_feature_names(pipeline):
    """Get feature names after optional selection."""
    vec = pipeline.named_steps["tfidf"]
    names = vec.get_feature_names_out()
    if "select" in pipeline.named_steps:
        selector = pipeline.named_steps["select"]
        names = names[selector.get_support()]
    return names