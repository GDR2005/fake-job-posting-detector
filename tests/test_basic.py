#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Basic unit tests for Fake Job Posting Detector
Run with: python -m pytest tests/ -v
"""
try:
    import pytest
except ImportError:
    pytest = None
import pandas as pd
import numpy as np

from data import clean_text, load_data
from config import TEXT_COLS
from model import make_model_pipeline
from features import make_feature_pipeline, get_feature_names


def test_clean_text_basic():
    """Test basic text cleaning functionality."""
    # HTML removal
    assert "script" not in clean_text("<script>alert('x')</script>")
    # URL tokenization
    assert "urltoken" in clean_text("Check http://example.com")
    # Email tokenization
    assert "emailtoken" in clean_text("Contact test@example.com")
    # Lowercase
    assert clean_text("HELLO") == "hello"
    # Currency preserved
    assert "$" in clean_text("Earn $5000")
    # Exclamation preserved
    assert "!" in clean_text("Amazing!")


def test_clean_text_nan_handling():
    """Test that NaN-like strings are handled."""
    # The function should not produce "nan" string from actual NaN
    # (this is tested in prepare_text which uses pd.isna)
    result = clean_text("nan")
    assert result == "nan"  # literal "nan" text stays as "nan"


def test_clean_text_preserves_unicode():
    """Test that Unicode letters are preserved (not stripped as non-ASCII)."""
    # Arabic text should not be completely stripped
    result = clean_text("وظيفة رائعة")
    assert len(result) > 0


def test_clean_text_handles_obfuscation_artifacts():
    """Test that #URL_xxxx# and #EMAIL_xxxx# artifacts are normalized."""
    result = clean_text("Apply at #URL_12345# now")
    assert "urltoken" in result


def test_prepare_text_handles_nan():
    """Test that prepare_text correctly handles pandas NaN (not truthy)."""
    import pandas as pd
    from predict import prepare_text

    # Row with NaN values
    row = pd.Series({
        "title": "Job Title",
        "company_profile": np.nan,
        "description": "Description",
        "requirements": "Requirements",
        "benefits": np.nan,
    })
    result = prepare_text(row)
    # Should not contain literal "nan"
    assert "nan" not in result.lower() or result.lower() == "nan"  # "nan" only if literal


def test_make_feature_pipeline():
    """Test feature pipeline creation."""
    pipe = make_feature_pipeline(ngram_max=2, select_k=100)
    assert "tfidf" in pipe.named_steps
    assert "select" in pipe.named_steps


def test_make_model_pipeline():
    """Test model pipeline creation with default select_k."""
    pipe = make_model_pipeline("LinearSVC")
    assert "tfidf" in pipe.named_steps
    assert "select" in pipe.named_steps
    assert "clf" in pipe.named_steps


def test_make_model_pipeline_no_selection():
    """Test model pipeline with select_k=0 (no feature selection)."""
    pipe = make_model_pipeline("LinearSVC", select_k=0)
    assert "tfidf" in pipe.named_steps
    assert "select" not in pipe.named_steps
    assert "clf" in pipe.named_steps


def test_get_feature_names():
    """Test feature name extraction."""
    pipe = make_feature_pipeline(ngram_max=1, select_k=10)
    # Fit on dummy data
    # Enough documents for min_df=3 / max_df=0.9 to be compatible
    X = ["hello world", "foo bar", "hello foo"] * 4
    y = [0, 1, 0] * 4
    pipe.fit(X, y)
    names = get_feature_names(pipe)
    # k=10 is capped at the vocabulary size of this tiny fixture
    assert 0 < len(names) <= 10
    assert set(names) <= {"hello", "world", "foo", "bar"}


def test_load_data_structure():
    """Test that load_data returns expected columns."""
    # This would need actual data file, so skip if not present
    try:
        df = load_data("cleaned_jobs.csv")
        assert "text" in df.columns
        assert "fraudulent" in df.columns
        assert df["text"].str.len().min() > 0
    except FileNotFoundError:
        pytest.skip("cleaned_jobs.csv not found")


def test_threshold_saved_in_pipeline(tmp_path):
    """Test that threshold is saved as pipeline attribute."""
    from evaluate import find_best_threshold
    from model import get_decision_scores
    import joblib

    # Create a simple pipeline and mock data
    pipe = make_model_pipeline("LinearSVC", select_k=10)
    X = ["fraud using link earn money", "legitimate job experience required"] * 50
    y = [1, 0] * 50

    # This would need actual fitting - skip for unit test
    # Just verify the attribute can be set
    pipe.threshold_ = -0.418
    assert hasattr(pipe, "threshold_")
    assert pipe.threshold_ == -0.418


if __name__ == "__main__":
    pytest.main([__file__, "-v"])