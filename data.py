#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data loading & preprocessing
"""
import re
import hashlib
import pandas as pd
import numpy as np

from .config import (
    TEXT_COLS, TARGET, SEED,
    URL_RE, EMAIL_RE, HTML_RE, NON_ASCII_RE, DIGITS_RE, NON_ALPHA_RE, SPACES_RE,
    URL_TOKEN_RE, EMAIL_TOKEN_RE,
    MINHASH_NUM_PERM, MINHASH_THRESHOLD, DEDUP_BY,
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


def _minhash_signature(text: str, num_perm: int = 128) -> np.ndarray:
    """Generate MinHash signature for a text using multiple hash functions."""
    # Simple character n-gram based MinHash
    shingles = set()
    words = text.split()
    for i in range(len(words) - 2):
        shingle = " ".join(words[i:i+3])
        shingles.add(shingle)

    if not shingles:
        return np.zeros(num_perm, dtype=np.uint64)

    # Generate hash values for each shingle
    signatures = np.full(num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
    for shingle in shingles:
        for i in range(num_perm):
            # Use different seed for each permutation
            h = hashlib.md5(f"{i}{shingle}".encode()).hexdigest()
            h_val = int(h, 16)
            if h_val < signatures[i]:
                signatures[i] = h_val
    return signatures


def deduplicate_minhash(df: pd.DataFrame, text_col: str = "text",
                         threshold: float = 0.85, num_perm: int = 128) -> pd.DataFrame:
    """
    Remove near-duplicate rows using MinHash LSH.
    Returns deduplicated DataFrame.
    """
    print(f"[dedup] Computing MinHash signatures for {len(df)} rows...")
    signatures = np.array([_minhash_signature(t, num_perm) for t in df[text_col]])

    # Simple LSH: band into bands, hash each band
    n_bands = 16
    rows_per_band = num_perm // n_bands

    buckets = {}
    for idx, sig in enumerate(signatures):
        for b in range(n_bands):
            band = tuple(sig[b*rows_per_band:(b+1)*rows_per_band])
            band_hash = hash(band)
            if band_hash not in buckets:
                buckets[band_hash] = []
            buckets[band_hash].append(idx)

    # Find candidates with Jaccard similarity > threshold
    to_remove = set()
    for bucket_indices in buckets.values():
        if len(bucket_indices) > 1:
            # Compare all pairs in bucket
            for i in range(len(bucket_indices)):
                for j in range(i+1, len(bucket_indices)):
                    idx_i, idx_j = bucket_indices[i], bucket_indices[j]
                    if idx_i in to_remove or idx_j in to_remove:
                        continue
                    # Compute Jaccard similarity
                    sig_i, sig_j = signatures[idx_i], signatures[idx_j]
                    jaccard = np.mean(sig_i == sig_j)
                    if jaccard >= threshold:
                        # Keep the first one, remove the rest
                        to_remove.add(max(idx_i, idx_j))

    df_dedup = df.drop(index=to_remove).reset_index(drop=True)
    print(f"[dedup] rows: {len(df)} -> {len(df_dedup)} (removed {len(to_remove)} near-duplicates)")
    return df_dedup


def load_data(path: str, deduplicate: bool = True) -> pd.DataFrame:
    """
    Load CSV, drop exact duplicates, optionally near-deduplicate, combine text columns, clean.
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

    if deduplicate and len(df) > 100:
        df = deduplicate_minhash(df, text_col="text",
                                  threshold=MINHASH_THRESHOLD, num_perm=MINHASH_NUM_PERM)

    return df


def train_test_split_stratified(df, test_size=0.2, random_state=42, group_col=None):
    """Stratified split returning X_train, X_test, y_train, y_test.

    If group_col is provided, uses GroupKFold to avoid leakage across groups.
    """
    from sklearn.model_selection import train_test_split, GroupShuffleSplit

    X = df["text"]
    y = df[TARGET].values

    if group_col is not None and group_col in df.columns:
        groups = df[group_col].values
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(gss.split(X, y, groups))
        return X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]

    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def get_group_kfold_splits(df, n_splits=5, random_state=42, group_col=None):
    """Generate GroupKFold splits for cross-validation."""
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    X = df["text"]
    y = df[TARGET].values

    if group_col is not None and group_col in df.columns:
        groups = df[group_col].values
        cv = GroupKFold(n_splits=n_splits)
        return list(cv.split(X, y, groups))

    # Fallback to stratified
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(cv.split(X, y))