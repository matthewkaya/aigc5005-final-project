"""Model card generation from verified registry and experiment records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from agentsfer.card import ModelCardError, ModelCardGenerator
from agentsfer.config import load_config
from agentsfer.registry import VersionedModelRegistry
from agentsfer.tracking import ExperimentTracker

MODEL_NAME = "tfidf_linear_svm"
DATASET_FINGERPRINT = "sha256:dataset-card-test-012345"


@pytest.fixture
def components(tmp_path: Path):
    config = load_config(env={})
    tracker = ExperimentTracker(
        config,
        records_dir=tmp_path / "runs",
        results_path=tmp_path / "reports" / "results.csv",
    )
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    generator = ModelCardGenerator(config, registry, tracker, output_dir=tmp_path / "model_cards")
    return config, tracker, registry, generator, tmp_path


def _register_run(components, *, include_test: bool = False):
    config, tracker, registry, _, tmp_path = components
    run = tracker.start_run(
        model_name=MODEL_NAME,
        hyperparameters={"C": 1.0, "ngram_range": [1, 2]},
        random_seed=42,
        dataset_fingerprint=DATASET_FINGERPRINT,
        library_versions={"scikit-learn": "1.10.0"},
    )
    tracker.complete_run(
        run,
        training_metrics={"macro_f1": 0.92},
        validation_metrics={
            "macro_f1": 0.86,
            "accuracy": 0.87,
            "latency_per_document_ms": 18.4,
        },
        training_duration_seconds=3.25,
        final_test_metrics={"macro_f1": 0.83} if include_test else None,
        final_selection_complete=include_test,
    )
    source = tmp_path / "classifier.joblib"
    source.write_bytes(b"test artifact bytes")
    version = registry.register(
        artifacts=source,
        artifact_type="classical",
        model_name=MODEL_NAME,
        experiment_id=run.run_id,
        model_settings={"C": 1.0, "class_weight": "balanced"},
        dataset_fingerprint=DATASET_FINGERPRINT,
        metrics={
            "macro_f1": 0.86,
            "accuracy": 0.87,
            "latency_per_document_ms": 18.4,
        },
        library_versions={"scikit-learn": "1.10.0"},
    )
    return version, run


def test_renders_required_sections_and_actual_recorded_results(components) -> None:
    _, _, _, generator, _ = components
    version, _ = _register_run(components)

    card = generator.render(version)

    for heading in ("## Intended use", "## Model", "## Data", "## Results", "## Limits"):
        assert heading in card
    assert version in card
    assert "0e9f5198e7e09f858834e544f96ec12436fdbb5e" in card
    assert DATASET_FINGERPRINT in card
    assert '"C": 1.0' in card
    assert "scikit-learn" in card
    assert "0.86" in card
    assert "latency\\_per\\_document\\_ms" in card
    assert "3.25 seconds" in card
    assert "synthetic/generated business documents" in card
    assert "Not recorded" in card  # test metrics were not supplied


def test_includes_final_test_metrics_only_when_recorded(components) -> None:
    _, _, _, generator, _ = components
    version, _ = _register_run(components, include_test=True)

    card = generator.render(version)

    assert "Recorded final test metrics:" in card
    assert r"| macro\_f1 | 0.83 |" in card


def test_card_includes_pinned_external_huggingface_artifact_reference(components) -> None:
    _, tracker, registry, generator, _ = components
    run = tracker.start_run(
        model_name="lightweight_huggingface",
        hyperparameters={"max_tokens": 128, "tokenizer": "distilbert-base-uncased"},
        random_seed=17,
        dataset_fingerprint=DATASET_FINGERPRINT,
        library_versions={"transformers": "5.27.0"},
    )
    tracker.complete_run(
        run,
        training_metrics={"macro_f1": 0.9},
        validation_metrics={"macro_f1": 0.88},
        training_duration_seconds=120.0,
    )
    version = registry.register_external_huggingface(
        repo_id="team/english-document-model",
        revision="c" * 40,
        files={
            "config.json": {
                "size_bytes": 8_000,
                "sha256": "d" * 64,
            },
            "model.safetensors": {
                "size_bytes": 2_000_000_000,
                "sha256": "e" * 64,
            },
        },
        model_name="lightweight_huggingface",
        experiment_id=run.run_id,
        model_settings={"max_tokens": 128},
        dataset_fingerprint=DATASET_FINGERPRINT,
        metrics={"macro_f1": 0.88},
        library_versions={"transformers": "5.27.0"},
    )

    card = generator.render(version)

    assert "**Artifact type:** huggingface\\_external" in card
    assert "team/english-document-model" in card
    assert "c" * 40 in card


def test_missing_metrics_are_marked_not_inferred(components) -> None:
    config, tracker, registry, generator, tmp_path = components
    run = tracker.start_run(
        model_name=MODEL_NAME,
        hyperparameters={},
        random_seed=42,
        dataset_fingerprint=DATASET_FINGERPRINT,
        library_versions={},
    )
    tracker.complete_run(
        run,
        training_metrics={},
        validation_metrics={},
        training_duration_seconds=0,
    )
    artifact = tmp_path / "empty-metrics.bin"
    artifact.write_bytes(b"model")
    version = registry.register(
        artifacts=artifact,
        artifact_type="classical",
        model_name=MODEL_NAME,
        experiment_id=run.run_id,
        model_settings={},
        dataset_fingerprint=DATASET_FINGERPRINT,
        metrics={},
        library_versions={},
    )

    card = generator.render(version)

    assert (
        "Registry metrics (each value must match a recorded experiment metric):\n\nNot recorded."
        in card
    )
    assert "Recorded training metrics:\n\nNot recorded." in card
    assert "Recorded validation metrics:\n\nNot recorded." in card
    assert "0.85" not in card


def test_generation_is_atomic_does_not_replace_cards_or_change_registry(components) -> None:
    _, _, registry, generator, _ = components
    version, _ = _register_run(components)
    version_dir = registry.root / version
    before = {
        path.relative_to(version_dir): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in version_dir.rglob("*")
        if path.is_file()
    }

    card_path = generator.generate(version)
    after = {
        path.relative_to(version_dir): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in version_dir.rglob("*")
        if path.is_file()
    }

    assert card_path.is_file()
    assert before == after
    with pytest.raises(ModelCardError, match="already exists"):
        generator.generate(version)


def test_rejects_missing_or_failed_experiment_record(components) -> None:
    _, tracker, registry, generator, tmp_path = components
    artifact = tmp_path / "orphan.bin"
    artifact.write_bytes(b"orphan model")
    version = registry.register(
        artifacts=artifact,
        artifact_type="classical",
        model_name=MODEL_NAME,
        experiment_id="00000000-0000-4000-8000-000000000001",
        model_settings={},
        dataset_fingerprint=DATASET_FINGERPRINT,
        metrics={},
        library_versions={},
    )
    with pytest.raises(ModelCardError, match="no readable experiment record"):
        generator.render(version)

    run = tracker.start_run(
        model_name=MODEL_NAME,
        hyperparameters={},
        random_seed=42,
        dataset_fingerprint=DATASET_FINGERPRINT,
        library_versions={},
    )
    tracker.fail_run(run, RuntimeError("private document body"))
    failed_artifact = tmp_path / "failed.bin"
    failed_artifact.write_bytes(b"failed model")
    failed_version = registry.register(
        artifacts=failed_artifact,
        artifact_type="classical",
        model_name=MODEL_NAME,
        experiment_id=run.run_id,
        model_settings={},
        dataset_fingerprint=DATASET_FINGERPRINT,
        metrics={},
        library_versions={},
    )
    with pytest.raises(ModelCardError, match="successfully completed"):
        generator.render(failed_version)


def test_rejects_metric_mismatch_between_registry_and_experiment(components) -> None:
    _, tracker, registry, generator, tmp_path = components
    run = tracker.start_run(
        model_name=MODEL_NAME,
        hyperparameters={},
        random_seed=42,
        dataset_fingerprint=DATASET_FINGERPRINT,
        library_versions={},
    )
    tracker.complete_run(
        run,
        training_metrics={},
        validation_metrics={"macro_f1": 0.75},
        training_duration_seconds=1,
    )
    source = tmp_path / "mismatch.bin"
    source.write_bytes(b"model")
    version = registry.register(
        artifacts=source,
        artifact_type="classical",
        model_name=MODEL_NAME,
        experiment_id=run.run_id,
        model_settings={},
        dataset_fingerprint=DATASET_FINGERPRINT,
        metrics={"macro_f1": 0.99},
        library_versions={},
    )

    with pytest.raises(ModelCardError, match="do not match"):
        generator.render(version)


def test_rejects_dataset_or_model_identity_mismatch(components) -> None:
    _, tracker, registry, generator, tmp_path = components
    run = tracker.start_run(
        model_name="other-model",
        hyperparameters={},
        random_seed=42,
        dataset_fingerprint=DATASET_FINGERPRINT,
        library_versions={},
    )
    tracker.complete_run(
        run,
        training_metrics={},
        validation_metrics={},
        training_duration_seconds=1,
    )
    source = tmp_path / "identity.bin"
    source.write_bytes(b"model")
    version = registry.register(
        artifacts=source,
        artifact_type="classical",
        model_name=MODEL_NAME,
        experiment_id=run.run_id,
        model_settings={},
        dataset_fingerprint=DATASET_FINGERPRINT,
        metrics={},
        library_versions={},
    )

    with pytest.raises(ModelCardError, match="model name does not match"):
        generator.render(version)


def test_rejects_corrupted_registry_metadata_before_rendering(components) -> None:
    _, _, registry, generator, _ = components
    version, _ = _register_run(components)
    metadata_path = registry.root / version / "metadata.json"
    metadata_path.chmod(0o644)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["model_name"] = "altered-model"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ModelCardError, match="Metadata integrity check failed"):
        generator.render(version)


@pytest.mark.parametrize("version", ["latest", "../v0001", "", "v1"])
def test_requires_explicit_well_formed_version(components, version: str) -> None:
    _, _, _, generator, _ = components
    with pytest.raises(ModelCardError, match="explicit version"):
        generator.render(version)


def test_never_includes_document_contents_or_failure_messages(components) -> None:
    _, tracker, registry, generator, tmp_path = components
    private_text = "secret_customer_invoice_reconciliation_9284"
    run = tracker.start_run(
        model_name=MODEL_NAME,
        hyperparameters={"C": 1.0},
        random_seed=42,
        dataset_fingerprint=DATASET_FINGERPRINT,
        library_versions={},
    )
    tracker.fail_run(run, RuntimeError(private_text))
    source = tmp_path / "private.bin"
    source.write_bytes(b"model")
    version = registry.register(
        artifacts=source,
        artifact_type="classical",
        model_name=MODEL_NAME,
        experiment_id=run.run_id,
        model_settings={"C": 1.0},
        dataset_fingerprint=DATASET_FINGERPRINT,
        metrics={},
        library_versions={},
    )

    with pytest.raises(ModelCardError):
        generator.render(version)
    assert private_text not in (registry.root / version / "metadata.json").read_text()
