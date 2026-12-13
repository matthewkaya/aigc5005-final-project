"""Leakage-controlled text feature extraction for classical classifiers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from agentsfer.contracts import TrainingExample


def tfidf_settings() -> dict[str, Any]:
    """Return reproducible TF-IDF feature extraction settings."""
    return {
        "analyzer": "word",
        "lowercase": True,
        "strip_accents": "unicode",
        "ngram_range": (1, 2),
        "min_df": 1,
        "max_df": 1.0,
        "max_features": 50000,
        "sublinear_tf": True,
        "use_idf": True,
        "smooth_idf": True,
        "norm": "l2",
    }


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """Create an unfitted TF-IDF vectorizer."""
    return TfidfVectorizer(**tfidf_settings())


def extract_texts(
    examples: Sequence[TrainingExample],
) -> list[str]:
    """Extract only permitted model input text."""
    return [example.text for example in examples]


def extract_labels(
    examples: Sequence[TrainingExample],
) -> list[str]:
    """Extract supervised learning target labels."""
    return [example.label for example in examples]
