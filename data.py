#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data loading & preprocessing
"""
import re
import hashlib
import pandas as pd
import numpy as np

try:
    from .config import (
        TEXT_COLS, TARGET, SEED,
        URL_RE, EMAIL_RE, HTML_RE, NON_ASCII_RE, DIGITS_RE, NON_ALPHA_RE, SPACES_RE,
        URL_TOKEN_RE, EMAIL_TOKEN_RE,
        MINHASH_NUM_PERM, MINHASH_THRESHOLD, DEDUP_BY,
    )
except ImportError:
    from config import (
        TEXT_COLS, TARGET, SEED,
        URL_RE, EMAIL_RE, HTML_RE, NON_ASCII_RE, DIGITS_RE, NON_ALPHA_RE, SPACES_RE,
        URL_TOKEN_RE, EMAIL_TOKEN_RE,
        MINHASH_NUM_PERM, MINHASH_THRESHOLD, DEDUP_BY,
    )


def clean_text(s: str) -> str:
    """Clean and normalize raw job posting text.
    
    Preserves: $, !, % and short digit patterns (e.g. $5000, 5k)
    as these are fraud/legit signals.
    """
    s = str(s).lower()
    s = HTML_RE.sub(" ", s)
    # Tokenize URLs/emails (keep signal, don't destroy)
    s = URL_RE.sub(" urltoken ", s)
    s = EMAIL_RE.sub(" emailtoken ", s)
    # Also catch template artifacts like #URL_xxxx# / #EMAIL_xxxx#
    s = URL_TOKEN_RE.sub(" urltoken ", s)
    s = EMAIL_TOKEN_RE.sub(" emailtoken ", s)
    # Keep unicode letters (multilingual safety) - only strip control chars
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", s)
    # Keep $, !, % as tokens (fraud signals), strip other punctuation
    s = re.sub(r"[$!%]", lambda m: f" {m.group()} ", s)
    # Replace long digit sequences but keep short ones (e.g. "5000", "5k" context)
    s = DIGITS_RE.sub(" numtoken ", s)
    # Remove remaining non-alpha except our preserved tokens
    s = re.sub(r"[^a-z\s$!%]", " ", s)
    s = SPACES_RE.sub(" ", s).strip()
    return s


def load_data(path: str) -> pd.DataFrame:
    """Load CSV and add cleaned text column."""
    df = pd.read_csv(path)
    df["text"] = (
        df["title"].fillna("") + " " +
        df["company_profile"].fillna("") + " " +
        df["description"].fillna("") + " " +
        df["requirements"].fillna("") + " " +
        df["benefits"].fillna("")
    ).apply(clean_text)
    return df


def train_test_split_stratified(df: pd.DataFrame, test_size=0.2, seed=SEED):
    """Stratified train/test split (no leakage)."""
    from sklearn.model_selection import train_test_split
    X = df["text"]
    y = df[TARGET].astype(int).values
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


# ============== Near-Duplicate Detection (MinHash) ==============

def _shingles(text: str, n: int = 3) -> set:
    """Generate character n-gram shingles from text."""
    text = text.lower().strip()
    if len(text) < n:
        return {text}
    return {text[i:i+n] for i in range(len(text) - n + 1)}


def _minhash_signature(shingles: set, num_perm: int = MINHASH_NUM_PERM) -> np.ndarray:
    """Compute MinHash signature for a set of shingles."""
    if not shingles:
        return np.zeros(num_perm, dtype=np.uint64)
    
    # Use hash of shingles
    max_hash = (1 << 32) - 1
    sig = np.full(num_perm, max_hash, dtype=np.uint64)
    
    for shingle in shingles:
        # Create multiple hash values using different seeds
        h = int(hashlib.md5(shingle.encode('utf-8')).hexdigest(), 16)
        for i in range(num_perm):
            # Simple universal hashing: (a*h + b) mod p
            hash_val = ((h * (i + 1) + i) % (2**32 - 1))
            if hash_val < sig[i]:
                sig[i] = hash_val
    return sig


def _jaccard_from_minhash(sig1: np.ndarray, sig2: np.ndarray) -> float:
    """Estimate Jaccard similarity from MinHash signatures."""
    return np.mean(sig1 == sig2)


def find_near_duplicates(df: pd.DataFrame, 
                         threshold: float = MINHASH_THRESHOLD,
                         num_perm: int = MINHASH_NUM_PERM,
                         subset_col: str = DEDUP_BY) -> list:
    """
    Find near-duplicate rows using MinHash.
    Returns list of indices to DROP (keeping first occurrence).
    """
    print(f"  [dedup] Computing MinHash signatures for {len(df)} rows...")
    
    # Compute signatures
    signatures = []
    for text in df[subset_col].fillna(""):
        shingles = _shingles(str(text))
        sig = _minhash_signature(shingles, num_perm)
        signatures.append(sig)
    
    # Find duplicates (O(n^2) but n~17k is fine; for larger use LSH)
    to_drop = set()
    n = len(signatures)
    
    # Use banding for efficiency (LSH-like)
    # Split signature into bands
    band_size = 8
    num_bands = num_perm // band_size
    
    # Build candidate pairs using band hashing
    from collections import defaultdict
    candidates = set()
    
    for band_idx in range(num_bands):
        buckets = defaultdict(list)
        start = band_idx * band_size
        end = start + band_size
        for idx in range(n):
            if idx in to_drop:
                continue
            band = tuple(signatures[idx][start:end])
            buckets[band].append(idx)
        
        for bucket_indices in buckets.values():
            if len(bucket_indices) > 1:
                for i in range(len(bucket_indices)):
                    for j in range(i + 1, len(bucket_indices)):
                        candidates.add((bucket_indices[i], bucket_indices[j]))
    
    print(f"  [dedup] Found {len(candidates)} candidate pairs to check...")
    
    # Verify candidates
    for i, j in candidates:
        if i in to_drop or j in to_drop:
            continue
        sim = _jaccard_from_minhash(signatures[i], signatures[j])
        if sim >= threshold:
            # Drop the later one (keep first)
            to_drop.add(max(i, j))
    
    print(f"  [dedup] Marked {len(to_drop)} near-duplicates for removal")
    return sorted(to_drop)


def deduplicate(df: pd.DataFrame, 
                 threshold: float = MINHASH_THRESHOLD,
                 subset_col: str = DEDUP_BY) -> pd.DataFrame:
    """Remove near-duplicate rows, keeping first occurrence."""
    drop_indices = find_near_duplicates(df, threshold=threshold, subset_col=subset_col)
    if not drop_indices:
        print("  [dedup] No near-duplicates found.")
        return df
    
    df_clean = df.drop(df.index[drop_indices]).reset_index(drop=True)
    removed = len(df) - len(df_clean)
    fraud_removed = df.iloc[drop_indices][TARGET].sum() if TARGET in df.columns else "?"
    print(f"  [dedup] Removed {removed} rows ({fraud_removed} fraud). "
          f"Remaining: {len(df_clean)} ({df_clean[TARGET].sum()} fraud)")
    return df_clean


# ============== Group-based Splitting ==============

def get_group_labels(df: pd.DataFrame, group_col: str = "company_profile") -> np.ndarray:
    """
    Create group labels for GroupKFold.
    Jobs from the same company (or same cleaned description prefix) get same group.
    """
    if group_col in df.columns and df[group_col].notna().sum() > len(df) * 0.3:
        # Use company_profile hash as group
        groups = df[group_col].fillna("").apply(
            lambda x: hashlib.md5(str(x).strip().lower()[:100].encode()).hexdigest()[:8]
        )
    else:
        # Fallback: group by first 100 chars of description
        groups = df["description"].fillna("").apply(
            lambda x: hashlib.md5(str(x).strip().lower()[:100].encode()).hexdigest()[:8]
        )
    
    # Convert to integer labels
    unique = {g: i for i, g in enumerate(groups.unique())}
    return groups.map(unique).values


def get_group_kfold_splits(df: pd.DataFrame, n_splits: int = 5, 
                            group_col: str = "company_profile"):
    """Generate GroupKFold splits that prevent same-company leakage."""
    from sklearn.model_selection import GroupKFold
    groups = get_group_labels(df, group_col)
    X = df["text"]
    y = df[TARGET].astype(int).values
    
    gkf = GroupKFold(n_splits=n_splits)
    for train_idx, test_idx in gkf.split(X, y, groups):
        yield train_idx, test_idx
