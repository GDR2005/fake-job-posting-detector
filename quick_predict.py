#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick interactive prediction - paste job details, get fraud decision score
"""
import sys
from pathlib import Path

# Support both `python quick_predict.py` and `python -m fake_job_posting_detector.quick_predict`
if __package__ in (None, ""):
    _PKG_DIR = Path(__file__).resolve().parent
    if str(_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR))
    from config import TEXT_COLS
    from data import clean_text
    from model import get_decision_scores
    from predict import get_saved_threshold, load_pipeline
else:
    from .config import TEXT_COLS
    from .data import clean_text
    from .model import get_decision_scores
    from .predict import get_saved_threshold, load_pipeline


def read_multiline(prompt: str) -> str:
    """Read multiple lines until empty line (double Enter)."""
    print(prompt)
    print("(Press Enter on empty line to finish)")
    lines = []
    while True:
        try:
            line = input()
            if line == "":
                break
            lines.append(line)
        except EOFError:
            break
    return "\n".join(lines)


def main():
    model_path = "results/LinearSVC_pipeline.joblib"
    if not Path(model_path).exists():
        print(f"Model not found at {model_path}. Run training first.")
        sys.exit(1)

    pipe = load_pipeline(model_path)
    # Use saved threshold from model, fallback to -0.418
    BEST_THRESHOLD = get_saved_threshold(pipe, -0.418)

    print("=" * 60)
    print("FAKE JOB POSTING DETECTOR - Quick Prediction")
    print("=" * 60)
    print(f"Model: LinearSVC + TF-IDF + Chi2(k=20000)")
    print(f"Threshold: {BEST_THRESHOLD:.3f} (tuned for max F1)")
    print("-" * 60)
    print("Enter job details below.")
    print("You can paste full text (multi-line) OR fill fields one by one.")
    print("Press Enter on EMPTY line to finish multi-line input.")
    print("=" * 60)

    # Option 1: Multi-line raw text paste
    print("\nOption 1: Paste full job text (multi-line)")
    raw = read_multiline("Paste job text:")

    if raw.strip():
        text = clean_text(raw)
    else:
        # Option 2: Field by field
        print("\nOption 2: Fill fields individually")
        print("(Press Enter to skip empty fields)")
        inputs = {}
        for col in TEXT_COLS:
            try:
                val = input(f"{col}: ").strip()
            except EOFError:
                val = ""
            inputs[col] = val if val else ""

        # Combine fields
        combined = " ".join(inputs[col] for col in TEXT_COLS)
        text = clean_text(combined)

    # Fallback: if piped input was consumed as a single block (common on Windows), use it.
    if not text and raw.strip():
        text = clean_text(raw)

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
    print(f"Prediction:     {'FRAUDULENT' if is_fraud else 'LEGITIMATE'}")
    print(f"Distance from threshold: {abs(score - BEST_THRESHOLD):.4f}")
    print("=" * 60)

    # Show top contributing terms (coef * TF-IDF weight)
    if hasattr(pipe.named_steps['clf'], 'coef_'):
        try:
            from .features import get_feature_names
        except ImportError:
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
            # Contribution = coefficient * TF-IDF value
            active_contribs = []
            for i in active_idx:
                contrib = coef[i] * X_vec[0, i]
                active_contribs.append((names[i], coef[i], X_vec[0, i], contrib))

            # Sort by absolute contribution (impact on decision)
            active_contribs.sort(key=lambda x: abs(x[3]), reverse=True)

            print("\nTop contributing terms (coef * TF-IDF weight):")
            print("  " + "-" * 56)
            fraud_terms = [(t, c, v, w) for t, c, v, w in active_contribs if c > 0]
            legit_terms = [(t, c, v, w) for t, c, v, w in active_contribs if c < 0]

            if fraud_terms:
                print("  Pushing toward FRAUD:")
                for term, c, val, contrib in fraud_terms[:5]:
                    print(f"    {term:<25} coef={c:+.3f} * tfidf={val:.3f} = {contrib:+.3f}")

            if legit_terms:
                print("  Pushing toward LEGITIMATE:")
                for term, c, val, contrib in legit_terms[:5]:
                    print(f"    {term:<25} coef={c:+.3f} * tfidf={val:.3f} = {contrib:+.3f}")


if __name__ == "__main__":
    main()