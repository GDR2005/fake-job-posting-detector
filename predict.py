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

from config import TEXT_COLS
from data import clean_text
from model import get_decision_scores


def load_pipeline(model_path: str):
    """Load a saved pipeline from disk."""
    return joblib.load(model_path)


def prepare_text(row):
    """Combine text columns and clean for a single row (dict or Series)."""
    texts = [str(row.get(col, "") or "") for col in TEXT_COLS]
    return clean_text(" ".join(texts))


def predict_single(pipeline, text: str, threshold: float = 0.0):
    """
    Predict fraud probability for a single job posting text.
    Returns (label, score, is_fraud).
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
    """
    df = pd.read_csv(csv_path)
    if text_col not in df.columns:
        df["text"] = df.apply(prepare_text, axis=1)
        text_col = "text"
    texts = df[text_col].fillna("").tolist()
    preds, scores = predict_batch(pipeline, texts, threshold)
    df["fraud_pred"] = preds
    df["fraud_score"] = scores
    return df


def main():
    ap = argparse.ArgumentParser(description="Predict fraud on new job postings")
    ap.add_argument("--model", required=True, help="Path to saved pipeline (.joblib)")
    ap.add_argument("--input", required=True, help="Input CSV file")
    ap.add_argument("--output", help="Output CSV file (default: adds _pred suffix)")
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="Decision threshold (default 0, use tuned value from training)")
    ap.add_argument("--text-col", default="text", help="Text column name in input CSV")
    args = ap.parse_args()

    pipeline = load_pipeline(args.model)
    print(f"Loaded model from {args.model}")

    df_out = predict_from_csv(pipeline, args.input, args.threshold, args.text_col)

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