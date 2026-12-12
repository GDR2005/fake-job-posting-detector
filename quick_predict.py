#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick interactive prediction - paste job details, get fraud probability
"""
import joblib
import sys
from pathlib import Path

from .config import TEXT_COLS
from .data import clean_text
from .model import get_decision_scores
from .predict import get_saved_threshold


def main():
    model_path = "results/LinearSVC_pipeline.joblib"
    if not Path(model_path).exists():
        print(f"Model not found at {model_path}. Run training first.")
        sys.exit(1)

    pipe = joblib.load(model_path)
    # Use saved threshold from model, fallback to -0.418
    BEST_THRESHOLD = get_saved_threshold(pipe, -0.418)

    print("=" * 60)
    print("FAKE JOB POSTING DETECTOR - Quick Prediction")
    print("=" * 60)
    print(f"Model: LinearSVC + TF-IDF + Chi2(k=20000)")
    print(f"Threshold: {BEST_THRESHOLD:.3f} (tuned for max F1)")
    print("-" * 60)
    print("Enter job details below.")
    print("You can paste full text OR fill fields one by one.")
    print("Press Enter on EMPTY line to submit.")
    print("=" * 60)

    # Collect input
    inputs = {}
    for col in TEXT_COLS:
        val = input(f"{col}: ").strip()
        inputs[col] = val if val else ""

    # Also allow raw text paste
    raw = input("\nOr paste full job text (optional): ").strip()
    if raw:
        text = clean_text(raw)
    else:
        # Combine fields
        combined = " ".join(inputs[col] for col in TEXT_COLS)
        text = clean_text(combined)

    if not text:
        print("No text provided.")
        return

    # Predict
    score = get_decision_scores(pipe, [text])[0]
    is_fraud = score > BEST_THRESHOLD

    print("\n" + "=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"Decision Score: {score:.4f}")
    print(f"Threshold:      {BEST_THRESHOLD:.4f}")
    print(f"Prediction:     {'🚨 FRAUDULENT' if is_fraud else '✅ LEGITIMATE'}")
    print(f"Distance from threshold: {abs(score - BEST_THRESHOLD):.4f}")
    print("=" * 60)

    # Show top contributing terms (simplified)
    if hasattr(pipe.named_steps['clf'], 'coef_'):
        from features import get_feature_names
        import numpy as np
        names = np.array(get_feature_names(pipe))
        coef = pipe.named_steps['clf'].coef_.ravel()
        # Find which features are active in this text
        vec = pipe.named_steps['tfidf']
        X_vec = vec.transform([text])
        if 'select' in pipe.named_steps:
            X_vec = pipe.named_steps['select'].transform(X_vec)
        active_idx = X_vec.nonzero()[1]
        if len(active_idx) > 0:
            active_coefs = [(names[i], coef[i], X_vec[0, i]) for i in active_idx]
            active_coefs.sort(key=lambda x: x[1], reverse=True)
            print("\nTop contributing terms in this posting:")
            for term, c, val in active_coefs[:10]:
                direction = "→ FRAUD" if c > 0 else "→ LEGIT"
                print(f"  {term:<30} coef={c:+.3f} {direction}")


if __name__ == "__main__":
    main()