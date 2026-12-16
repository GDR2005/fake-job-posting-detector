#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fake Job Posting Detector - A scikit-learn pipeline for detecting fraudulent job postings.
"""
__version__ = "1.0.0"
__author__ = "GDR2005"

# Expose main functions for programmatic use
try:
    from .data import load_data, clean_text
    from .features import make_feature_pipeline, make_tfidf, get_feature_names
    from .model import make_model_pipeline, get_decision_scores
    from .evaluate import (
        cross_validate_model,
        find_best_threshold,
        evaluate_on_test,
        get_top_terms,
        save_metrics,
    )
    from .predict import load_pipeline, predict_single, predict_batch, predict_from_csv
except ImportError:
    from data import load_data, clean_text
    from features import make_feature_pipeline, make_tfidf, get_feature_names
    from model import make_model_pipeline, get_decision_scores
    from evaluate import (
        cross_validate_model,
        find_best_threshold,
        evaluate_on_test,
        get_top_terms,
        save_metrics,
    )
    from predict import load_pipeline, predict_single, predict_batch, predict_from_csv

__all__ = [
    "load_data",
    "clean_text",
    "make_feature_pipeline",
    "make_tfidf",
    "get_feature_names",
    "make_model_pipeline",
    "get_decision_scores",
    "cross_validate_model",
    "find_best_threshold",
    "evaluate_on_test",
    "get_top_terms",
    "save_metrics",
    "load_pipeline",
    "predict_single",
    "predict_batch",
    "predict_from_csv",
]