"""Automated tests for Agentsfer classical classifiers and adapters."""

import json
import math

import pytest
from agentsfer.classical import (
    MajorityClassClassifier,
    TfidfLinearSVMClassifier,
    TfidfLogisticRegressionClassifier,
    build_adapter,
)
from agentsfer.config import load_config
from agentsfer.contracts import Prediction, TextClassifier, TrainingExample
from agentsfer.registry import _safe_metadata

MODEL_IDS = (
    "majority_class",
    "tfidf_logistic_regression",
    "tfidf_linear_svm",
)

CLASSES = ("invoice", "receipt", "purchase_order")

CLASSIFIER_TYPES = (
    MajorityClassClassifier,
    TfidfLogisticRegressionClassifier,
    TfidfLinearSVMClassifier,
)


@pytest.fixture
def training_examples():
    """Return synthetic training examples."""
    return [
        TrainingExample("invoice billing amount", "invoice"),
        TrainingExample("invoice outstanding balance", "invoice"),
        TrainingExample("invoice payment subtotal", "invoice"),
        TrainingExample("receipt cash transaction", "receipt"),
        TrainingExample("receipt payment received", "receipt"),
        TrainingExample("receipt purchase confirmation", "receipt"),
        TrainingExample("purchase order supplier quantity", "purchase_order"),
        TrainingExample("purchase order procurement items", "purchase_order"),
        TrainingExample("purchase order requested goods", "purchase_order"),
    ]


@pytest.fixture
def validation_examples():
    """Return synthetic validation examples."""
    return [
        TrainingExample(
            "invoice billing amount validationonlytoken",
            "invoice",
        ),
        TrainingExample(
            "receipt cash transaction validationonlytoken",
            "receipt",
        ),
        TrainingExample(
            "purchase order supplier quantity validationonlytoken",
            "purchase_order",
        ),
    ]


@pytest.fixture
def config():
    """Load the validated application configuration."""
    return load_config()


@pytest.mark.parametrize("classifier_type", CLASSIFIER_TYPES)
def test_classifier_contract(classifier_type):
    """Verify implementation of the shared classifier contract."""
    model = classifier_type(classes=CLASSES)

    assert isinstance(model, TextClassifier)
    assert model.classes == CLASSES


@pytest.mark.parametrize("classifier_type", CLASSIFIER_TYPES)
def test_unfitted_prediction_rejected(classifier_type):
    """Reject predictions before model fitting."""
    model = classifier_type(classes=CLASSES)

    with pytest.raises(RuntimeError):
        model.predict("invoice billing amount")


@pytest.mark.parametrize("classifier_type", CLASSIFIER_TYPES)
def test_empty_training_rejected(classifier_type):
    """Reject empty training datasets."""
    model = classifier_type(classes=CLASSES)

    with pytest.raises(ValueError):
        model.fit([], [], seed=42)


@pytest.mark.parametrize("classifier_type", CLASSIFIER_TYPES)
def test_unknown_training_label_rejected(classifier_type):
    """Reject labels outside the configured classes."""
    model = classifier_type(classes=CLASSES)

    training = [
        TrainingExample("unknown document", "unknown"),
    ]

    with pytest.raises(ValueError):
        model.fit(training, [], seed=42)


@pytest.mark.parametrize("classifier_type", CLASSIFIER_TYPES)
def test_prediction_contract(
    classifier_type,
    training_examples,
    validation_examples,
):
    """Verify valid normalized scores for every configured class."""
    model = classifier_type(classes=CLASSES)

    model.fit(
        training_examples,
        validation_examples,
        seed=42,
    )

    prediction = model.predict("invoice billing amount")

    assert isinstance(prediction, Prediction)
    assert prediction.label in CLASSES
    assert set(prediction.scores) == set(CLASSES)

    assert all(math.isfinite(score) and 0.0 <= score <= 1.0 for score in prediction.scores.values())

    assert sum(prediction.scores.values()) == pytest.approx(1.0)
    assert prediction.confidence == prediction.scores[prediction.label]


@pytest.mark.parametrize("classifier_type", CLASSIFIER_TYPES)
def test_empty_prediction_rejected(
    classifier_type,
    training_examples,
    validation_examples,
):
    """Reject empty and whitespace-only prediction inputs."""
    model = classifier_type(classes=CLASSES)

    model.fit(
        training_examples,
        validation_examples,
        seed=42,
    )

    for value in ("", "   "):
        with pytest.raises(ValueError):
            model.predict(value)


@pytest.mark.parametrize("classifier_type", CLASSIFIER_TYPES)
def test_reproducible_predictions(
    classifier_type,
    training_examples,
    validation_examples,
):
    """Verify reproducibility under an identical random seed."""
    first = classifier_type(classes=CLASSES)
    second = classifier_type(classes=CLASSES)

    first.fit(training_examples, validation_examples, seed=42)
    second.fit(training_examples, validation_examples, seed=42)

    for example in validation_examples:
        first_prediction = first.predict(example.text)
        second_prediction = second.predict(example.text)

        assert first_prediction.label == second_prediction.label

        assert dict(first_prediction.scores) == pytest.approx(
            dict(second_prediction.scores),
            abs=1e-12,
            rel=0.0,
        )


def test_majority_class_frequency():
    """Verify the majority class and empirical frequencies."""
    model = MajorityClassClassifier(classes=("invoice", "receipt"))

    training = [
        TrainingExample("invoice amount", "invoice"),
        TrainingExample("invoice balance", "invoice"),
        TrainingExample("receipt payment", "receipt"),
    ]

    model.fit(training, [], seed=42)

    prediction = model.predict("synthetic business record")

    assert prediction.label == "invoice"
    assert prediction.scores["invoice"] == pytest.approx(2 / 3)
    assert prediction.scores["receipt"] == pytest.approx(1 / 3)


def test_majority_class_deterministic_tie():
    """Verify lexicographic tie-breaking."""
    model = MajorityClassClassifier(classes=("receipt", "invoice"))

    training = [
        TrainingExample("receipt payment", "receipt"),
        TrainingExample("invoice amount", "invoice"),
    ]

    model.fit(training, [], seed=42)

    assert model.predict("synthetic business record").label == "invoice"


@pytest.mark.parametrize(
    "classifier_type",
    (
        TfidfLogisticRegressionClassifier,
        TfidfLinearSVMClassifier,
    ),
)
def test_validation_vocabulary_excluded(
    classifier_type,
    training_examples,
    validation_examples,
):
    """Ensure TF-IDF is fitted exclusively on training examples."""
    model = classifier_type(classes=CLASSES)

    model.fit(
        training_examples,
        validation_examples,
        seed=42,
    )

    vectorizer = model._pipeline.named_steps["tfidf"]

    assert "validationonlytoken" not in vectorizer.vocabulary_

    original_vocabulary = dict(vectorizer.vocabulary_)

    for example in validation_examples:
        model.predict(example.text)

    assert vectorizer.vocabulary_ == original_vocabulary


@pytest.mark.parametrize(
    "classifier_type",
    (
        TfidfLogisticRegressionClassifier,
        TfidfLinearSVMClassifier,
    ),
)
def test_synthetic_classification(
    classifier_type,
    training_examples,
    validation_examples,
):
    """Verify classification of distinguishable synthetic documents."""
    model = classifier_type(classes=CLASSES)

    model.fit(
        training_examples,
        validation_examples,
        seed=42,
    )

    for example in validation_examples:
        assert model.predict(example.text).label == example.label


def test_binary_svm_scores():
    """Verify normalized decision scores for binary SVM."""
    model = TfidfLinearSVMClassifier(classes=("invoice", "receipt"))

    training = [
        TrainingExample("invoice billing amount", "invoice"),
        TrainingExample("invoice outstanding balance", "invoice"),
        TrainingExample("receipt cash transaction", "receipt"),
        TrainingExample("receipt payment received", "receipt"),
    ]

    model.fit(training, [], seed=42)

    prediction = model.predict("invoice billing amount")

    assert prediction.label == "invoice"
    assert len(prediction.scores) == 2
    assert sum(prediction.scores.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_adapter_configuration(model_id, config):
    """Verify model identifiers, artifact types, and class mappings."""
    adapter = build_adapter(model_id, config)

    model = adapter.create_model(seed=42)

    assert adapter.model_id == model_id
    assert adapter.artifact_type == "classical"
    assert model.model_id == model_id
    assert model.classes == config.dataset.categories
    assert isinstance(model, TextClassifier)


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_adapter_metadata_safety(model_id, config):
    """Verify compatibility with registry metadata security."""
    adapter = build_adapter(model_id, config)

    settings = dict(adapter.model_settings(seed=42))
    parameters = dict(adapter.hyperparameters(seed=42))

    json.dumps(settings)
    json.dumps(parameters)

    _safe_metadata(settings, "model_settings")
    _safe_metadata(parameters, "hyperparameters")

    assert config.models.text_only is True
    assert "text_only" not in settings
    assert "text_column" not in settings


def test_svm_score_limitation(config):
    """Ensure SVM scores are not represented as calibrated probabilities."""
    adapter = build_adapter("tfidf_linear_svm", config)

    settings = adapter.model_settings(seed=42)

    assert settings["score_type"] == ("softmax_normalized_decision_scores")

    assert settings["probability_calibration_applied"] is False

    assert settings["score_limitation"] == ("uncalibrated_svm_decision_scores")


def test_unsupported_adapter_rejected(config):
    """Reject unknown model identifiers."""
    with pytest.raises(ValueError):
        build_adapter("unsupported_model", config)


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_unfitted_serialization_rejected(model_id, config, tmp_path):
    """Prevent serialization of unfitted models."""
    adapter = build_adapter(model_id, config)
    model = adapter.create_model(seed=42)

    with pytest.raises(ValueError):
        adapter.save_artifacts(model, tmp_path)


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_serialization_round_trip(model_id, config, tmp_path):
    """Verify trusted local artifact serialization and restoration."""
    adapter = build_adapter(model_id, config)
    model = adapter.create_model(seed=42)

    training = [
        TrainingExample(
            f"{label.replace('_', ' ')} {suffix}",
            label,
        )
        for label in config.dataset.categories
        for suffix in (
            "business record",
            "authorized reference",
            "transaction confirmation",
        )
    ]

    validation = [
        TrainingExample(
            f"{label.replace('_', ' ')} validationonlytoken",
            label,
        )
        for label in config.dataset.categories
    ]

    model.fit(training, validation, seed=42)

    artifacts = adapter.save_artifacts(model, tmp_path)

    assert set(artifacts) == {"model.joblib"}

    artifact = tmp_path / "model.joblib"

    assert artifact.is_file()
    assert artifact.stat().st_size > 0

    restored = adapter.deserialize_model(artifact)

    assert restored.model_id == model.model_id
    assert restored.classes == model.classes

    for example in validation:
        original = model.predict(example.text)
        recovered = restored.predict(example.text)

        assert original.label == recovered.label

        assert dict(original.scores) == pytest.approx(
            dict(recovered.scores),
            abs=1e-12,
            rel=0.0,
        )

    if model_id != "majority_class":
        original_vectorizer = model._pipeline.named_steps["tfidf"]
        restored_vectorizer = restored._pipeline.named_steps["tfidf"]

        assert original_vectorizer.vocabulary_ == (restored_vectorizer.vocabulary_)

        assert "validationonlytoken" not in (restored_vectorizer.vocabulary_)


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_classical_registry_integration(model_id, config, tmp_path):
    """Verify classical model registration and integrity-checked loading."""
    import hashlib
    import uuid

    import joblib
    import numpy
    import sklearn
    from agentsfer.registry import VersionedModelRegistry

    adapter = build_adapter(model_id, config)
    model = adapter.create_model(seed=42)

    training = [
        TrainingExample(
            f"{label.replace('_', ' ')} {suffix}",
            label,
        )
        for label in config.dataset.categories
        for suffix in (
            "business record",
            "authorized reference",
            "transaction confirmation",
        )
    ]

    validation = [
        TrainingExample(
            f"{label.replace('_', ' ')} validationonlytoken",
            label,
        )
        for label in config.dataset.categories
    ]

    model.fit(training, validation, seed=42)

    predictions = [model.predict(example.text) for example in validation]

    accuracy = sum(
        prediction.label == example.label
        for prediction, example in zip(
            predictions,
            validation,
            strict=True,
        )
    ) / len(validation)

    fingerprint = hashlib.sha256(b"synthetic-classical-registry-integration").hexdigest()

    registry = VersionedModelRegistry(
        config,
        root=tmp_path / "registry",
    )

    artifacts = adapter.save_artifacts(
        model,
        tmp_path / "staging",
    )

    version = registry.register(
        artifacts=artifacts,
        artifact_type=adapter.artifact_type,
        model_name=model_id,
        experiment_id=str(uuid.uuid4()),
        model_settings=adapter.model_settings(seed=42),
        dataset_fingerprint=fingerprint,
        metrics={"accuracy": accuracy},
        library_versions={
            "joblib": joblib.__version__,
            "numpy": numpy.__version__,
            "scikit-learn": sklearn.__version__,
        },
    )

    assert version == "v0001"

    verified = registry.verify(version)

    assert set(verified) == {"model.joblib"}
    assert verified["model.joblib"].is_file()

    metadata = registry.metadata(version)

    assert metadata["artifact_type"] == "classical"
    assert metadata["dataset_fingerprint"] == fingerprint

    restored = registry.load_verified(
        version,
        adapter.deserialize_model,
    )

    assert restored.model_id == model_id
    assert restored.classes == model.classes

    for example, original in zip(
        validation,
        predictions,
        strict=True,
    ):
        recovered = restored.predict(example.text)

        assert recovered.label == original.label

        assert dict(recovered.scores) == pytest.approx(
            dict(original.scores),
            abs=1e-12,
            rel=0.0,
        )

    assert registry.list_versions() == (version,)
