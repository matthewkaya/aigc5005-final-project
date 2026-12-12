"""Automated tests for leakage-controlled text feature extraction."""

import pytest
from agentsfer.contracts import TrainingExample
from agentsfer.features import (
    build_tfidf_vectorizer,
    extract_labels,
    extract_texts,
    tfidf_settings,
)
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer


@pytest.fixture
def training_examples():
    """Provide synthetic training examples."""
    return [
        TrainingExample("invoice payment amount", "invoice"),
        TrainingExample("receipt cash transaction", "receipt"),
        TrainingExample("invoice billing balance", "invoice"),
    ]


def test_tfidf_settings():
    """Verify reproducible feature extraction settings."""
    settings = tfidf_settings()

    assert settings["analyzer"] == "word"
    assert settings["lowercase"] is True
    assert settings["strip_accents"] == "unicode"
    assert settings["ngram_range"] == (1, 2)
    assert settings["max_features"] == 50000
    assert settings["sublinear_tf"] is True
    assert settings["use_idf"] is True
    assert settings["norm"] == "l2"


def test_tfidf_settings_are_independent():
    """Ensure settings cannot mutate future configurations."""
    settings = tfidf_settings()
    settings["max_features"] = 10

    assert tfidf_settings()["max_features"] == 50000


def test_vectorizer_type():
    """Verify the expected vectorizer implementation."""
    vectorizer = build_tfidf_vectorizer()

    assert isinstance(vectorizer, TfidfVectorizer)


def test_vectorizer_is_initially_unfitted():
    """Ensure feature extraction starts without learned data."""
    vectorizer = build_tfidf_vectorizer()

    with pytest.raises(NotFittedError):
        vectorizer.transform(["invoice payment"])


def test_vectorizers_are_independent():
    """Ensure separate models receive independent vectorizers."""
    first = build_tfidf_vectorizer()
    second = build_tfidf_vectorizer()

    assert first is not second


def test_extract_texts(training_examples):
    """Verify that only permitted example text is extracted."""
    assert extract_texts(training_examples) == [
        "invoice payment amount",
        "receipt cash transaction",
        "invoice billing balance",
    ]


def test_extract_labels(training_examples):
    """Verify that supervised target labels are preserved."""
    assert extract_labels(training_examples) == [
        "invoice",
        "receipt",
        "invoice",
    ]


def test_empty_example_extraction():
    """Verify consistent behavior for empty sequences."""
    assert extract_texts([]) == []
    assert extract_labels([]) == []


def test_validation_vocabulary_leakage(training_examples):
    """Ensure validation-only tokens never enter the vocabulary."""
    vectorizer = build_tfidf_vectorizer()

    vectorizer.fit(extract_texts(training_examples))

    original_vocabulary = dict(vectorizer.vocabulary_)

    vectorizer.transform(
        [
            "invoice validationonlytoken",
        ]
    )

    assert "validationonlytoken" not in vectorizer.vocabulary_
    assert vectorizer.vocabulary_ == original_vocabulary


def test_feature_dimensions_are_consistent(training_examples):
    """Verify identical feature dimensions across partitions."""
    vectorizer = build_tfidf_vectorizer()

    training_matrix = vectorizer.fit_transform(extract_texts(training_examples))

    validation_matrix = vectorizer.transform(
        [
            "invoice payment",
            "receipt transaction",
        ]
    )

    assert training_matrix.shape[0] == 3
    assert validation_matrix.shape[0] == 2
    assert training_matrix.shape[1] == validation_matrix.shape[1]


def test_unigram_and_bigram_features(training_examples):
    """Verify both unigram and bigram feature extraction."""
    vectorizer = build_tfidf_vectorizer()

    vectorizer.fit(extract_texts(training_examples))

    assert "invoice" in vectorizer.vocabulary_
    assert "invoice payment" in vectorizer.vocabulary_
