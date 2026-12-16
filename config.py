#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration & constants for Fake Job Posting Detector
"""
from pathlib import Path
import re

# Project paths
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

# Data
TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
TARGET = "fraudulent"

# Text cleaning (compiled regexes)
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_RE = re.compile(r"\S+@\S+")
HTML_RE = re.compile(r"<[^>]+>")
# Keep Unicode letters (for non-English content), replace only control chars
NON_ASCII_RE = re.compile(r"[\x00-\x1F\x7F-\x9F]+")
# Keep digits but normalize long sequences (salary amounts) - replace 4+ digits
DIGITS_RE = re.compile(r"\d{4,}")
# Keep underscores, currency symbols ($ £ €), exclamation, but remove other punctuation
NON_ALPHA_RE = re.compile(r"[^a-z_\s$£€!]")
SPACES_RE = re.compile(r"\s+")

# Obfuscation artifact patterns (from raw data preprocessing)
URL_TOKEN_RE = re.compile(r"#URL_\w+#")
EMAIL_TOKEN_RE = re.compile(r"#EMAIL_\w+#")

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

# Near-deduplication (MinHash)
MINHASH_NUM_PERM = 128
MINHASH_THRESHOLD = 0.85
DEDUP_BY = "company_profile"  # or "template" for text-based

# Bootstrap confidence intervals
BOOTSTRAP_N_ITER = 1000
BOOTSTRAP_CONFIDENCE = 0.95

# Hyperparameter search
PARAM_GRID = {
    "LinearSVC": {
        "clf__C": [0.1, 1.0, 10.0],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [2, 3, 5],
        "tfidf__max_df": [0.85, 0.9, 0.95],
        "select__k": [10000, 20000, 30000],
    },
    "LogisticRegression": {
        "clf__C": [0.1, 1.0, 10.0, 100.0],
        "clf__class_weight": [None, "balanced"],
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "tfidf__min_df": [2, 3, 5],
        "tfidf__max_df": [0.85, 0.9, 0.95],
        "select__k": [10000, 20000, 30000],
    },
}

# Defaults
DEFAULT_MODEL = "LinearSVC"
DEFAULT_NGRAM_MAX = 2
DEFAULT_SELECT_K = SELECT_K
DEFAULT_N_JOBS = 1
