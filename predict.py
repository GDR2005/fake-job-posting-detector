#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inference: load trained pipeline and predict on new job postings
"""
import argparse
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

try:
    from .config import TEXT_COLS
    from .data import clean_text
    from .model import get_decision_scores
except ImportError:
    from config import TEXT_COLS
    from data import clean_text
    from model import get_decision_scores


def load_pipeline(model_path: str):
    """Load a saved pipeline/model bundle from disk.

    Supports:
    - raw sklearn Pipeline (optionally with `threshold_` attribute)
    - dict bundle: {"pipeline": Pipeline, "threshold": float, ...}
    """
    obj = joblib.load(model_path)
    if isinstance(obj, dict) and "pipeline" in obj:
        pipe = obj["pipeline"]
        # Normalize threshold storage
        if "threshold" in obj and not hasattr(pipe, "threshold_"):
            try:
                pipe.threshold_ = float(obj["threshold"])
            except Exception:
                pass
        # Preserve metadata for callers that may want it
        pipe._bundle_meta = {k: v for k, v in obj.items() if k != "pipeline"}
        return pipe
    return obj


def get_saved_threshold(pipeline, default: float = 0.0) -> float:
    """Extract saved threshold from pipeline/bundle, or return default."""
    # dict bundle
    if isinstance(pipeline, dict):
        if "threshold" in pipeline:
            try:
                return float(pipeline["threshold"])
            except Exception:
                return default
        pipeline = pipeline.get("pipeline", pipeline)
    # pipeline attribute
    if hasattr(pipeline, "threshold_"):
        try:
            return float(getattr(pipeline, "threshold_"))
        except Exception:
            return default
    # metadata from normalized bundle
    meta = getattr(pipeline, "_bundle_meta", None)
    if isinstance(meta, dict) and "threshold" in meta:
        try:
            return float(meta["threshold"])
        except Exception:
            return default
    return default


def prepare_text(row):
    """Combine text columns and clean for a single row (dict or Series).

    Handles NaN properly (pandas NaN is truthy, so `or ""` doesn't work).
    Uses pd.isna() to correctly detect missing values.
    """
    import pandas as pd
    texts = []
    for col in TEXT_COLS:
        val = row.get(col, "")
        if pd.isna(val):
            val = ""
        texts.append(str(val))
    return clean_text(" ".join(texts))


def predict_single(pipeline, text: str, threshold: float = 0.0):
    """
    Predict fraud decision score for a single job posting text.
    Returns (label, score, is_fraud).
    Note: score is a decision function value (LinearSVC), NOT a probability.
    """
    score = get_decision_scores(pipeline, [text])[0]
    is_fraud = score > threshold
    return int(is_fraud), float(score), bool(is_fraud)


def predict_batch(pipeline, texts, threshold: float = 0.0):
    """Predict on a list of texts."""
    scores = get_decision_scores(pipeline, texts)
    preds = (scores > threshold).astype(int)
    return preds, scores


def predict_from_csv(pipeline, csv_path: str, threshold: float = 0.0, text_col: str = "text"):
    """
    Predict on a CSV file. If 'text' column doesn't exist, tries to build it
    from standard columns (title, description, etc.).
    Applies clean_text to ensure consistency with training preprocessing.
    """
    df = pd.read_csv(csv_path)
    if text_col not in df.columns:
        df["text"] = df.apply(prepare_text, axis=1)
        text_col = "text"
    # IMPORTANT: Apply clean_text to pre-joined text column to match training preprocessing
    # (raw HTML, URLs, numbers, etc. must be normalized to urltoken/numtoken/etc.)
    texts = df[text_col].fillna("").map(clean_text).tolist()
    preds, scores = predict_batch(pipeline, texts, threshold)
    df["fraud_pred"] = preds
    df["fraud_score"] = scores
    return df


def main():
    ap = argparse.ArgumentParser(description="Predict fraud on new job postings")
    ap.add_argument("--model", required=True, help="Path to saved pipeline (.joblib)")
    ap.add_argument("--input", required=True, help="Input CSV file")
    ap.add_argument("--output", help="Output CSV file (default: adds _pred suffix)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="Decision threshold (default: use tuned value saved in model, or 0 if not saved)")
    ap.add_argument("--text-col", default="text", help="Text column name in input CSV")
    args = ap.parse_args()

    pipeline = load_pipeline(args.model)
    print(f"Loaded model from {args.model}")

    # Use saved threshold from model if available, else default to 0
    threshold = args.threshold if args.threshold is not None else get_saved_threshold(pipeline)
    print(f"Using threshold: {threshold:.4f}")

    df_out = predict_from_csv(pipeline, args.input, threshold, args.text_col)

    if args.output:
        out_path = args.output
    else:
        p = Path(args.input)
        out_path = p.parent / f"{p.stem}_pred{p.suffix}"

    df_out.to_csv(out_path, index=False)
    print(f"Predictions saved to {out_path}")
    print(f"Fraud detected: {df_out['fraud_pred'].sum()} / {len(df_out)}")


if __name__ == "__main__":
    main()