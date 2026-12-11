"""Fixture tests for the compact Hugging Face adapter. They do not download Hub weights."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from agentsfer.config import load_config
from agentsfer.contracts import Prediction, TrainingExample
from agentsfer.models.pretrained import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    TOKENIZER_REVISION,
    HuggingFaceDocumentClassifier,
    HuggingFaceTrainingAdapter,
    PretrainedModelError,
    build_adapter,
)
from agentsfer.tracking import is_sensitive_metadata_key


def _examples(labels: tuple[str, ...]) -> list[TrainingExample]:
    return [TrainingExample(text=f"{label} hello", label=label) for label in labels]


def _tiny_source(directory: Path, labels: tuple[str, ...]) -> None:
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    directory.mkdir(parents=True)
    vocab_path = directory / "vocab.txt"
    tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", *labels]
    vocab_path.write_text("\n".join(tokens) + "\n", encoding="utf-8")
    config = BertConfig(
        vocab_size=len(tokens),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        num_labels=len(labels),
        id2label={index: label for index, label in enumerate(labels)},
        label2id={label: index for index, label in enumerate(labels)},
    )
    BertForSequenceClassification(config).save_pretrained(directory)
    BertTokenizer(vocab_file=str(vocab_path), do_lower_case=True).save_pretrained(directory)


def _fitted_classifier(directory: Path, labels: tuple[str, ...]) -> HuggingFaceDocumentClassifier:
    _tiny_source(directory, labels)
    classifier = HuggingFaceDocumentClassifier(
        labels,
        source=str(directory),
        revision=None,
        tokenizer_source=str(directory),
        tokenizer_revision=None,
        settings={
            "learning_rate": 1e-3,
            "epochs": 1,
            "batch_size": 4,
            "max_length": 16,
            "max_characters": 100,
        },
    )
    rows = _examples(labels)
    classifier.fit(rows, rows, seed=17)
    return classifier


def test_build_adapter_records_the_pinned_bert_tiny_revision() -> None:
    adapter = build_adapter("lightweight_huggingface", load_config(env={}))

    assert isinstance(adapter, HuggingFaceTrainingAdapter)
    assert adapter.model_id == "lightweight_huggingface"
    assert adapter.artifact_type == "huggingface"
    settings = adapter.hyperparameters(42)
    assert settings["base_model_id"] == BASE_MODEL_ID
    assert settings["base_model_revision"] == BASE_MODEL_REVISION
    assert settings["tokenizer_revision"] == TOKENIZER_REVISION
    assert settings["model_license"] == "Apache-2.0"
    assert settings == adapter.model_settings(42)
    assert all(
        not any(character.isspace() for character in str(value)) for value in settings.values()
    )
    assert not any(is_sensitive_metadata_key(key) for key in settings)


def test_build_adapter_rejects_a_different_model_id() -> None:
    with pytest.raises(PretrainedModelError, match="lightweight_huggingface"):
        build_adapter("distilbert", load_config(env={}))


def test_external_revision_must_be_an_immutable_commit() -> None:
    adapter = build_adapter("lightweight_huggingface", load_config(env={}))

    with pytest.raises(PretrainedModelError, match="40-character"):
        adapter.resolve_external_artifact(
            "google/bert_uncased_L-2_H-128_A-2", "main", ("config.json",)
        )


def test_fit_save_and_reload_keep_the_label_order_and_probabilities(
    tmp_path: Path,
) -> None:
    config = load_config(env={})
    labels = config.dataset.categories
    classifier = _fitted_classifier(tmp_path / "source", labels)
    original = classifier.predict("invoice hello")
    saved = tmp_path / "saved"
    files = build_adapter("lightweight_huggingface", config).save_artifacts(classifier, saved)
    loaded = HuggingFaceDocumentClassifier.load(saved)
    reloaded = loaded.predict("invoice hello")

    assert "labels.json" in files
    assert loaded.classes == labels
    assert reloaded.label == original.label
    assert reloaded.label in labels
    assert set(reloaded.scores) == set(labels)
    assert all(0.0 <= score <= 1.0 for score in reloaded.scores.values())
    assert abs(sum(reloaded.scores.values()) - 1.0) < 1e-6
    assert isinstance(original, Prediction)
    sidecar = json.loads((saved / "labels.json").read_text(encoding="utf-8"))
    assert sidecar["labels"] == list(labels)


def test_unfitted_and_empty_documents_are_refused(tmp_path: Path) -> None:
    labels = ("invoice", "receipt")
    _tiny_source(tmp_path / "source", labels)
    classifier = HuggingFaceDocumentClassifier(
        labels,
        source=str(tmp_path / "source"),
        revision=None,
        tokenizer_source=str(tmp_path / "source"),
        tokenizer_revision=None,
        settings={
            "learning_rate": 1e-3,
            "epochs": 1,
            "batch_size": 2,
            "max_length": 16,
            "max_characters": 100,
        },
    )

    with pytest.raises(PretrainedModelError, match="not been fitted"):
        classifier.predict("invoice hello")
    with pytest.raises(PretrainedModelError, match="outside the configured classes"):
        classifier.fit(
            [TrainingExample("invoice hello", "quote")],
            _examples(labels),
            seed=17,
        )
    classifier.fit(_examples(labels), _examples(labels), seed=17)
    with pytest.raises(PretrainedModelError, match="Enter document text"):
        classifier.predict("   ")
