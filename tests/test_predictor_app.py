"""Predictor and app checks for explicit versions, bad input, and missing models."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from agentsfer.config import ConfigurationError, load_config
from agentsfer.contracts import Prediction
from agentsfer.predictor import Predictor, PredictorError
from agentsfer.registry import VersionedModelRegistry
from app import classify, listen_address

from tests.test_pretrained import _fitted_classifier

_EXPERIMENT = "00000000-0000-4000-8000-000000000017"


class _FixedClassifier:
    model_id = "lightweight_huggingface"
    classes = ("invoice", "receipt")

    def predict(self, text: str) -> Prediction:
        del text
        return Prediction("invoice", {"invoice": 0.75, "receipt": 0.25})


def _predictor(limit: int = 20) -> Predictor:
    return Predictor(
        _FixedClassifier(),
        version="v0001",
        root=Path("registry"),
        max_document_characters=limit,
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "must be a string"),
        (12, "must be a string"),
        ("", "Enter document text"),
        ("   ", "Enter document text"),
        ("x" * 21, "longer than 20"),
    ],
)
def test_predictor_rejects_bad_documents(text: object, message: str) -> None:
    with pytest.raises(PredictorError, match=message):
        _predictor().predict(text)


def test_app_returns_a_suggestion_and_a_clear_input_error() -> None:
    predictor = _predictor()

    suggestion = classify("invoice hello", predictor)
    error = classify("   ", predictor)

    assert "Suggested label: invoice" in suggestion
    assert "invoice: 0.750" in suggestion
    assert "not an automatic routing decision" in suggestion
    assert "invoice hello" not in suggestion
    assert error == "Enter document text before asking for a label."


def test_selected_huggingface_version_loads_through_the_registry(tmp_path: Path) -> None:
    config = load_config(env={})
    labels = config.dataset.categories
    classifier = _fitted_classifier(tmp_path / "source", labels)
    bundle = tmp_path / "bundle"
    classifier.save(bundle)
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    version = registry.register(
        artifacts=bundle,
        artifact_type="huggingface",
        model_name="lightweight_huggingface",
        experiment_id=_EXPERIMENT,
        model_settings={"max_characters": 100, "max_length": 16},
        dataset_fingerprint="sha256:fixture-pretrained",
        metrics={"macro_f1": 0.5},
        library_versions={"transformers": "5.27.0"},
    )
    predictor = Predictor.from_environment(
        {
            "AGENTSFER_MODEL_VERSION": version,
            "AGENTSFER_REGISTRY_DIRECTORY": str(registry.root),
            "AGENTSFER_CONFIG": "configs/base.yaml",
        }
    )
    prediction = predictor.predict("invoice hello")

    assert predictor.version == version
    assert prediction.label in labels
    assert abs(sum(prediction.scores.values()) - 1.0) < 1e-6


def test_configuration_overrides_still_apply(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="eight unique categories"):
        Predictor.from_environment(
            {
                "AGENTSFER_REGISTRY_DIRECTORY": str(tmp_path),
                "AGENTSFER__DATASET__CATEGORIES": "invoice",
            }
        )


def test_listen_address_stays_local_unless_the_space_sets_it() -> None:
    assert listen_address({}) == ("127.0.0.1", 7860)
    assert listen_address({"GRADIO_SERVER_NAME": "0.0.0.0", "GRADIO_SERVER_PORT": "7860"}) == (
        "0.0.0.0",
        7860,
    )


def test_missing_version_names_the_requested_version_and_does_not_guess(tmp_path: Path) -> None:
    with pytest.raises(PredictorError, match="v9999") as missing:
        Predictor.from_environment(
            {
                "AGENTSFER_MODEL_VERSION": "v9999",
                "AGENTSFER_REGISTRY_DIRECTORY": str(tmp_path / "empty"),
            }
        )
    with pytest.raises(PredictorError, match="Set AGENTSFER_MODEL_VERSION"):
        Predictor.from_environment({"AGENTSFER_REGISTRY_DIRECTORY": str(tmp_path / "empty")})

    assert "Available versions: none" in str(missing.value)


def test_tampered_artifact_is_refused_before_it_is_loaded(tmp_path: Path) -> None:
    config = load_config(env={})
    classifier = _fitted_classifier(tmp_path / "source", config.dataset.categories)
    bundle = tmp_path / "bundle"
    classifier.save(bundle)
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    version = registry.register(
        artifacts=bundle,
        artifact_type="huggingface",
        model_name="lightweight_huggingface",
        experiment_id=_EXPERIMENT,
        model_settings={"max_characters": 100},
        dataset_fingerprint="sha256:fixture-pretrained",
        metrics={"macro_f1": 0.5},
        library_versions={"transformers": "5.27.0"},
    )
    artifact = registry.root / version / "artifacts" / "labels.json"
    artifact.chmod(0o644)
    artifact.write_text(artifact.read_text(encoding="utf-8") + " ", encoding="utf-8")

    with pytest.raises(PredictorError, match="integrity"):
        Predictor.from_environment(
            {
                "AGENTSFER_MODEL_VERSION": version,
                "AGENTSFER_REGISTRY_DIRECTORY": str(registry.root),
            }
        )


def test_classical_version_reports_that_its_adapter_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(env={})
    artifact = tmp_path / "pipeline.joblib"
    artifact.write_bytes(b"not-a-real-model")
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    version = registry.register(
        artifacts=artifact,
        artifact_type="classical",
        model_name="tfidf_logistic_regression",
        experiment_id=_EXPERIMENT,
        model_settings={"C": 1.0},
        dataset_fingerprint="sha256:fixture-classical",
        metrics={"macro_f1": 0.5},
        library_versions={"scikit-learn": "1.10.0"},
    )
    monkeypatch.setitem(sys.modules, "agentsfer.classical", None)

    with pytest.raises(PredictorError, match="classical model adapter is not available"):
        Predictor.from_environment(
            {
                "AGENTSFER_MODEL_VERSION": version,
                "AGENTSFER_REGISTRY_DIRECTORY": str(registry.root),
            }
        )
