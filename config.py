#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration & constants for Fake Job Posting Detector
"""
from pathlib import Path

# Project paths
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

# Data
TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
TARGET = "fraudulent"

# Text cleaning
URL_RE = r"(https?://\S+|www\.\S+)"
EMAIL_RE = r"\S+@\S+"
HTML_RE = r"<[^>]+>"
NON_ASCII_RE = r"[^\x00-\x7F]+"
DIGITS_RE = r"\d+"
NON_ALPHA_RE = r"[^a-z_\s]"
SPACES_RE = r"\s+"

# TF-IDF
TFIDF_PARAMS = {
    "stop_words": "english",
    "ngram_range": (1, 2),
    "min_df": 3,
    "max_df": 0.9,
    "sublinear_tf": True,
    "max_features": 200_000,
    "dtype": "float32",
}

# Feature selection
SELECT_K = 20_000  # 0 = no feature selection

# Models (no class_weight)
MODEL_PARAMS = {
    "LinearSVC": {"C": 1.0, "random_state": 42, "max_iter": 10_000},
    "LogisticRegression": {"C": 10.0, "solver": "liblinear", "random_state": 42},
}

# Training
SEED = 42
TEST_SIZE = 0.2
CV_SPLITS = 5
CV_SCORING = ["accuracy", "precision", "recall", "f1", "average_precision"]

# Defaults
DEFAULT_MODEL = "LinearSVC"
DEFAULT_NGRAM_MAX = 2
DEFAULT_SELECT_K = SELECT_K
DEFAULT_N_JOBS = 1