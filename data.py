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
        MINHASH_NUM_PERM, MINHASH_THRESHOLD, DEDUP_BY, GROUP_BY,
    )
except ImportError:
    from config import (
        TEXT_COLS, TARGET, SEED,
        URL_RE, EMAIL_RE, HTML_RE, NON_ASCII_RE, DIGITS_RE, NON_ALPHA_RE, SPACES_RE,
        URL_TOKEN_RE, EMAIL_TOKEN_RE,
        MINHASH_NUM_PERM, MINHASH_THRESHOLD, DEDUP_BY, GROUP_BY,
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
    # Remove remaining punctuation but keep Unicode letters, digits and preserved tokens
    s = NON_ALPHA_RE.sub(" ", s)
    s = SPACES_RE.sub(" ", s).strip()
    return s


def load_data(path: str, deduplicate: bool = True, dedup_col: str = DEDUP_BY) -> pd.DataFrame:
    """Load CSV, drop exact duplicates, add cleaned text, and optionally deduplicate.

    Parameters
    ----------
    path : str
        CSV file to load.
    deduplicate : bool
        Remove near-duplicate postings with MinHash (default: True).
    dedup_col : str
        Column compared for near-duplicates (default: combined cleaned ``text``).
    """
    df = pd.read_csv(path)
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) != n0:
        print(f"[data] rows: {n0} -> {len(df)} after dropping {n0 - len(df)} exact duplicates")

    df["text"] = (
        df[TEXT_COLS]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .map(clean_text)
    )
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    if deduplicate and len(df) > 100:
        df = _deduplicate_df(df, subset_col=dedup_col)
    return df


def train_test_split_stratified(df: pd.DataFrame, test_size=0.2, seed=SEED,
                                random_state=None, group_col=None):
    """Train/test split with optional group-aware splitting.

    ``random_state`` is accepted as an alias for ``seed`` for compatibility with
    older callers. Returns pandas Series so the original row indices remain
    available to callers (used to build CV splits from the training rows).
    """
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    rs = seed if random_state is None else random_state
    X = df["text"]
    y = df[TARGET].astype(int)

    if group_col is not None and group_col in df.columns:
        groups = df[group_col].fillna("").astype(str).str.strip()
        empty = groups == ""
        if empty.any():
            # Missing groups must not become one giant group: give each its own ID
            groups = groups.astype(object)
            groups[empty] = [f"__singleton_{i}" for i in np.flatnonzero(empty.to_numpy())]
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=rs)
        train_idx, test_idx = next(gss.split(X, y, groups))
        return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=rs)


# ============== Near-Duplicate Detection (MinHash) ==============

def _shingles(text: str, n: int = 3) -> set:
    """Generate word n-gram shingles from text (word order preserved)."""
    words = str(text).lower().split()
    if len(words) < n:
        return {" ".join(words)} if words else {""}
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def _minhash_signature(shingles: set, num_perm: int = MINHASH_NUM_PERM) -> np.ndarray:
    """Compute a MinHash signature for a set of shingles (vectorized).

    Uses the same universal hash ``(h * (i + 1) + i) mod (2**32 - 1)`` as before,
    but evaluates all permutations at once so deduplicating ~18k rows is fast.
    """
    if not shingles:
        return np.full(num_perm, (1 << 32) - 1, dtype=np.uint64)

    modulus = np.uint64((1 << 32) - 1)
    base = np.fromiter(
        (int(hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest(), 16) % (1 << 32)
         for s in shingles),
        dtype=np.uint64,
        count=len(shingles),
    )
    perm = np.arange(num_perm, dtype=np.uint64)
    hashes = (base[:, None] * (perm[None, :] + 1) + perm[None, :]) % modulus
    return hashes.min(axis=0)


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


# Alias used by load_data (its boolean ``deduplicate`` argument shadows the function)
_deduplicate_df = deduplicate


# ============== Group-based Splitting ==============

def get_group_labels(df: pd.DataFrame, group_col: str = GROUP_BY) -> np.ndarray:
    """
    Create group labels for GroupKFold.
    Jobs from the same company (or same cleaned description prefix) get same group.
    """
    if group_col in df.columns and df[group_col].notna().sum() > len(df) * 0.3:
        source = df[group_col].fillna("").astype(str).str.strip().str.lower()
    elif "description" in df.columns:
        # Fallback: group by first 100 chars of description
        source = df["description"].fillna("").astype(str).str.strip().str.lower()
    else:
        source = pd.Series([""] * len(df), index=df.index)

    groups = source.apply(lambda x: hashlib.md5(x[:100].encode()).hexdigest()[:8])
    empty = source == ""
    if empty.any():
        # Missing group values become unique singletons instead of one large group
        groups[empty] = [f"__singleton_{i}" for i in np.flatnonzero(empty.to_numpy())]
    
    # Convert to integer labels
    unique = {g: i for i, g in enumerate(groups.unique())}
    return groups.map(unique).values


def get_group_kfold_splits(df: pd.DataFrame, n_splits: int = 5, 
                           group_col: str = GROUP_BY, seed: int = SEED):
    """Return CV splits as a list, using GroupKFold when a group column exists."""
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    X = df["text"]
    y = df[TARGET].astype(int).values
    if group_col is not None and group_col in df.columns:
        groups = get_group_labels(df, group_col)
        gkf = GroupKFold(n_splits=n_splits)
        return list(gkf.split(X, y, groups))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(X, y))
