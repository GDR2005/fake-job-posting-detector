#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data loading & preprocessing
"""
import re
import pandas as pd

from .config import (
    TEXT_COLS, TARGET, SEED,
    URL_RE, EMAIL_RE, HTML_RE, NON_ASCII_RE, DIGITS_RE, NON_ALPHA_RE, SPACES_RE,
    URL_TOKEN_RE, EMAIL_TOKEN_RE,
)

# Compile regex patterns once
URL_RE_C = re.compile(URL_RE)
EMAIL_RE_C = re.compile(EMAIL_RE)
HTML_RE_C = re.compile(HTML_RE)
NON_ASCII_RE_C = re.compile(NON_ASCII_RE)
DIGITS_RE_C = re.compile(DIGITS_RE)
NON_ALPHA_RE_C = re.compile(NON_ALPHA_RE)
SPACES_RE_C = re.compile(SPACES_RE)
URL_TOKEN_RE_C = re.compile(URL_TOKEN_RE)
EMAIL_TOKEN_RE_C = re.compile(EMAIL_TOKEN_RE)


def clean_text(s: str) -> str:
    """Normalize and clean a single text string.

    Preserves:
    - Unicode letters (non-English content)
    - Currency symbols ($ £ €)
    - Exclamation marks (!)
    - Short digit sequences (1-3 digits like years, counts)
    Handles:
    - HTML tags, URLs, emails -> tokens
    - Long digit sequences (4+) -> numtoken (salaries, phone numbers)
    - Obfuscation artifacts (#URL_xxxx#, #EMAIL_xxxx#) -> urltoken/emailtoken
    """
    s = s.lower()
    s = HTML_RE_C.sub(" ", s)
    s = URL_RE_C.sub(" urltoken ", s)
    s = EMAIL_RE_C.sub(" emailtoken ", s)
    # Handle obfuscation artifacts from raw data
    s = URL_TOKEN_RE_C.sub(" urltoken ", s)
    s = EMAIL_TOKEN_RE_C.sub(" emailtoken ", s)
    s = NON_ASCII_RE_C.sub(" ", s)  # Only remove control chars, keep Unicode letters
    s = DIGITS_RE_C.sub(" numtoken ", s)  # Only 4+ digit sequences
    s = NON_ALPHA_RE_C.sub(" ", s)  # Keep $ £ € ! and underscores
    return SPACES_RE_C.sub(" ", s).strip()


def load_data(path: str) -> pd.DataFrame:
    """
    Load CSV, drop exact duplicates, combine text columns, clean.
    Returns DataFrame with 'text' and 'fraudulent' columns.
    """
    df = pd.read_csv(path)
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[data] rows: {n0} -> {len(df)} after dropping exact duplicates")

    df["text"] = (
        df[TEXT_COLS]
        .fillna("")
        .agg(" ".join, axis=1)
        .map(clean_text)
    )
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


def train_test_split_stratified(df, test_size=0.2, random_state=42):
    """Stratified split returning X_train, X_test, y_train, y_test."""
    from sklearn.model_selection import train_test_split
    X = df["text"]
    y = df[TARGET].values
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)