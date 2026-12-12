"""Training/evaluation integration tests using tiny synthetic documents and doubles."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest
from agentsfer.card import ModelCardGenerator
from agentsfer.config import load_config
from agentsfer.contracts import DatasetSplit, DataSplit, DocumentRecord, Prediction, TrainingExample
from agentsfer.evaluate import (
    EvaluationError,
    EvaluationSummary,
    FinalEvaluationCampaign,
    aggregate_metrics,
    evaluate_model,
    freeze_validation_selection,
)
from agentsfer.registry import VersionedModelRegistry
from agentsfer.tracking import ExperimentTracker
from agentsfer.train import (
    ExternalHubArtifact,
    TrainingData,
    TrainingIntegrationError,
    TrainingOrchestrator,
    load_default_adapters,
    seed_everything,
)


def _split(name: DataSplit, label_to_issuer: dict[str, str], *, bad_label: str | None = None):
    records = []
    for index, (label, issuer) in enumerate(label_to_issuer.items()):
        predicted = bad_label if index == 0 and bad_label else label
        records.append(
            DocumentRecord(
                doc_id=f"{name.value}-{index}-private-id",
                split=name,
                document_type=label,
                locale="en",
                company=issuer,
                source="synthetic",
                file_content=f"label={predicted}; synthetic body {index}",
            )
        )
    return DatasetSplit(name, tuple(records))


class FixtureClassifier:
    def __init__(self, model_id: str, classes: tuple[str, ...]) -> None:
        self._model_id = model_id
        self._classes = classes
        self.fit_examples: tuple[TrainingExample, ...] = ()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def classes(self) -> tuple[str, ...]:
        return self._classes

    def fit(self, training, validation, *, seed: int) -> None:
        assert training and validation
        assert all(isinstance(item, TrainingExample) for item in (*training, *validation))
        self.fit_examples = tuple(training)

    def predict(self, text: str) -> Prediction:
        label = text.split("label=", maxsplit=1)[1].split(";", maxsplit=1)[0]
        if label not in self._classes:
            label = self._classes[0]
        return Prediction(label, {category: float(category == label) for category in self._classes})


class FixtureAdapter:
    artifact_type = "classical"

    def __init__(self, model_id: str, classes: tuple[str, ...]) -> None:
        self.model_id = model_id
        self.classes = classes
        self.models: list[FixtureClassifier] = []

    def create_model(self, *, seed: int) -> FixtureClassifier:
        model = FixtureClassifier(self.model_id, self.classes)
        self.models.append(model)
        return model

    def hyperparameters(self, *, seed: int):
        return {"fixture_seed": seed, "max_tokens": 16}

    def model_settings(self, *, seed: int):
        return {"fixture": True, "seed": seed}

    def save_artifacts(self, model: FixtureClassifier, directory: Path):
        artifact = directory / "model.joblib"
        artifact.write_bytes(f"test-double:{model.model_id}".encode())
        return {"model.joblib": artifact}

    def deserialize_model(self, verified_artifact: Path) -> FixtureClassifier:
        if not verified_artifact.is_file():
            verified_artifact = verified_artifact / "model.joblib"
        model_id = verified_artifact.read_bytes().decode().split(":", maxsplit=1)[1]
        return FixtureClassifier(model_id, self.classes)


@pytest.fixture
def components(tmp_path: Path):
    config = load_config(env={})
    tracker = ExperimentTracker(
        config, records_dir=tmp_path / "runs", results_path=tmp_path / "reports" / "results.csv"
    )
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    cards = ModelCardGenerator(
        config, registry, tracker, output_dir=tmp_path / "registry" / "cards"
    )
    return config, tracker, registry, cards, tmp_path


def _register_fixture_artifact(tmp_path: Path, model_id: str = "selected"):
    config = load_config(env={})
    registry = VersionedModelRegistry(config, root=tmp_path / "fixture-registry")
    artifact = tmp_path / "fixture-model.joblib"
    artifact.write_bytes(model_id.encode())
    run_id = str(uuid4())
    version = registry.register(
        artifacts=artifact,
        artifact_type="classical",
        model_name=model_id,
        experiment_id=run_id,
        model_settings={"fixture": True},
        dataset_fingerprint="sha256:fixture-data",
        metrics={"macro_f1": 1.0},
        library_versions={"python": "3.12"},
    )

    def deserialize(path: Path) -> FixtureClassifier:
        model_file = path if path.is_file() else path / "model.joblib"
        return FixtureClassifier(model_file.read_bytes().decode(), config.dataset.categories)

    return registry, version, run_id, deserialize


def test_evaluation_reports_aggregate_class_and_redacted_error_metrics() -> None:
    classes = ("invoice", "purchase_order")
    validation = _split(
        DataSplit.VALIDATION,
        {"invoice": "issuer-v1", "purchase_order": "issuer-v2"},
        bad_label="purchase_order",
    )
    result = evaluate_model(
        FixtureClassifier("fixture", classes), validation, classes, warmup_runs=1
    )

    assert result.metrics["accuracy"] == 0.5
    assert result.per_class["invoice"]["support"] == 1
    assert result.confusion == [[0, 1], [0, 1]]
    assert result.incorrect_count == 1
    assert "invoice-validation-0-private-id" not in json.dumps(result.to_dict())
    assert len(result.errors[0]["document_id_sha256_prefix"]) == 16
    assert aggregate_metrics([result, result])["macro_f1"]["std"] == 0


def test_error_analysis_includes_at_least_ten_incorrect_rows_when_available() -> None:
    classes = ("invoice", "purchase_order")
    rows = DatasetSplit(
        DataSplit.VALIDATION,
        tuple(
            DocumentRecord(
                doc_id=f"private-{index}",
                split=DataSplit.VALIDATION,
                document_type="invoice",
                locale="en",
                company=f"issuer-{index}",
                source="synthetic",
                file_content="label=purchase_order; synthetic",
            )
            for index in range(12)
        ),
    )
    result = evaluate_model(FixtureClassifier("fixture", classes), rows, classes, warmup_runs=0)
    assert result.incorrect_count == 12
    assert len(result.errors) == 12
    assert "private-0" not in json.dumps(result.errors)


def test_selection_uses_validation_and_effective_ties_prefer_latency() -> None:
    classes = ("invoice", "purchase_order")
    rows = _split(
        DataSplit.VALIDATION,
        {"invoice": "issuer-v", "purchase_order": "issuer-v2"},
    )
    fast = evaluate_model(FixtureClassifier("fast", classes), rows, classes, warmup_runs=0)
    slow = EvaluationSummary(
        split=fast.split,
        metrics={**fast.metrics, "macro_f1": fast.metrics["macro_f1"] - 0.005},
        per_class=fast.per_class,
        confusion=fast.confusion,
        latency=type(fast.latency)(
            p50_ms=20, p95_ms=30, sample_count=1, device="cpu", batch_size=1
        ),
        sample_count=fast.sample_count,
        incorrect_count=0,
        errors=(),
    )
    selection = freeze_validation_selection({"fast": [fast], "slow": [slow]}, tie_delta=0.01)
    assert selection.model_id == "fast"
    with pytest.raises(EvaluationError, match="validation results only"):
        freeze_validation_selection(
            {"test": [EvaluationSummary(**{**fast.to_dict(), "split": DataSplit.TEST})]},
            tie_delta=0.01,
        )


def test_final_evaluation_is_lazy_frozen_and_once_per_campaign(tmp_path: Path) -> None:
    classes = ("invoice", "purchase_order")
    validation = evaluate_model(
        FixtureClassifier("selected", classes),
        _split(DataSplit.VALIDATION, {"invoice": "issuer-v", "purchase_order": "issuer-v2"}),
        classes,
        warmup_runs=0,
    )
    selection = freeze_validation_selection({"selected": [validation]}, tie_delta=0.01)
    registry, version, run_id, deserialize = _register_fixture_artifact(tmp_path)
    selection = replace(selection, registry_version=version, run_id=run_id)
    calls = []

    def loader():
        calls.append(True)
        return _split(DataSplit.TEST, {"invoice": "issuer-t", "purchase_order": "issuer-t2"})

    campaign = FinalEvaluationCampaign("holdout-1", tmp_path / "reports")
    with pytest.raises(TypeError):
        campaign.evaluate_final(selection=selection, model=FixtureClassifier("selected", classes))
    assert not calls
    campaign.evaluate_final(
        selection=selection,
        registry=registry,
        deserializer=deserialize,
        test_loader=loader,
        classes=classes,
        warmup_runs=0,
    )
    assert len(calls) == 1
    report = json.loads((tmp_path / "reports" / "final.json").read_text())
    assert report["campaigns"]["holdout-1"]["selected_model_id"] == "selected"
    assert report["campaigns"]["holdout-1"]["validation_aggregates"]["selected"]["macro_f1"]
    assert report["campaigns"]["holdout-1"]["validation_results"]["selected"]
    with pytest.raises(EvaluationError, match="already been attempted"):
        campaign.evaluate_final(
            selection=selection,
            registry=registry,
            deserializer=deserialize,
            test_loader=loader,
            classes=classes,
            warmup_runs=0,
        )
    assert len(calls) == 1


def test_final_evaluation_rejects_issuer_overlap_and_records_failed_attempt(tmp_path: Path) -> None:
    classes = ("invoice", "purchase_order")
    validation = evaluate_model(
        FixtureClassifier("selected", classes),
        _split(DataSplit.VALIDATION, {"invoice": "issuer-v", "purchase_order": "issuer-v2"}),
        classes,
        warmup_runs=0,
    )
    selection = freeze_validation_selection({"selected": [validation]}, tie_delta=0.01)
    registry, version, run_id, deserialize = _register_fixture_artifact(tmp_path)
    selection = replace(selection, registry_version=version, run_id=run_id)
    campaign = FinalEvaluationCampaign("leakage-check", tmp_path / "reports")
    with pytest.raises(EvaluationError, match="Issuer overlap"):
        campaign.evaluate_final(
            selection=selection,
            registry=registry,
            deserializer=deserialize,
            test_loader=lambda: _split(
                DataSplit.TEST, {"invoice": "issuer-v", "purchase_order": "issuer-t2"}
            ),
            classes=classes,
            warmup_runs=0,
            excluded_issuers={"ISSUER-V"},
        )
    with pytest.raises(EvaluationError, match="already been attempted"):
        campaign.evaluate_final(
            selection=selection,
            registry=registry,
            deserializer=deserialize,
            test_loader=lambda: _split(
                DataSplit.TEST, {"invoice": "issuer-t", "purchase_order": "issuer-t2"}
            ),
            classes=classes,
            warmup_runs=0,
        )


def test_final_evaluation_rejects_another_registered_model_version_before_test_access(
    tmp_path: Path,
) -> None:
    classes = ("invoice", "purchase_order")
    validation = evaluate_model(
        FixtureClassifier("selected", classes),
        _split(DataSplit.VALIDATION, {"invoice": "v1", "purchase_order": "v2"}),
        classes,
        warmup_runs=0,
    )
    selection = freeze_validation_selection({"selected": [validation]}, tie_delta=0.01)
    registry, version, run_id, deserialize = _register_fixture_artifact(tmp_path)
    second_artifact = tmp_path / "other-model.joblib"
    second_artifact.write_bytes(b"other")
    other_run_id = str(uuid4())
    other_version = registry.register(
        artifacts=second_artifact,
        artifact_type="classical",
        model_name="other-model",
        experiment_id=other_run_id,
        model_settings={},
        dataset_fingerprint="sha256:fixture-data",
        metrics={"macro_f1": 0.5},
        library_versions={},
    )
    wrong_selection = replace(selection, registry_version=other_version, run_id=other_run_id)
    test_calls = []

    with pytest.raises(EvaluationError, match="does not match the frozen"):
        FinalEvaluationCampaign("wrong-version", tmp_path / "reports").evaluate_final(
            selection=wrong_selection,
            registry=registry,
            deserializer=deserialize,
            test_loader=lambda: test_calls.append(True),
            classes=classes,
            warmup_runs=0,
        )
    assert not test_calls
    assert version != other_version


def test_final_evaluation_verifies_artifact_before_test_access(tmp_path: Path) -> None:
    classes = ("invoice", "purchase_order")
    validation = evaluate_model(
        FixtureClassifier("selected", classes),
        _split(DataSplit.VALIDATION, {"invoice": "v1", "purchase_order": "v2"}),
        classes,
        warmup_runs=0,
    )
    selection = freeze_validation_selection({"selected": [validation]}, tie_delta=0.01)
    registry, version, run_id, deserialize = _register_fixture_artifact(tmp_path)
    selection = replace(selection, registry_version=version, run_id=run_id)
    artifact = registry.root / version / "artifacts" / "fixture-model.joblib"
    if not artifact.exists():
        artifact = next((registry.root / version / "artifacts").iterdir())
    artifact.chmod(0o644)
    artifact.write_bytes(b"tampered after registration")
    test_calls = []

    with pytest.raises(EvaluationError, match="integrity-load selected model"):
        FinalEvaluationCampaign("tampered-artifact", tmp_path / "reports").evaluate_final(
            selection=selection,
            registry=registry,
            deserializer=deserialize,
            test_loader=lambda: test_calls.append(True),
            classes=classes,
            warmup_runs=0,
        )
    assert not test_calls


class ExternalFixtureAdapter(FixtureAdapter):
    artifact_type = "huggingface_external"

    def __init__(self, model_id: str, classes: tuple[str, ...], cache_dir: Path) -> None:
        super().__init__(model_id, classes)
        self.cache_dir = cache_dir
        self.revision = "a" * 40
        self.weights = f"external-test-double:{model_id}".encode()
        self.deserialized = False

    def save_artifacts(self, model: FixtureClassifier, directory: Path):
        del directory  # No weight copy is created beneath the project registry.
        return ExternalHubArtifact(
            repo_id="team/synthetic-test-model",
            revision=self.revision,
            files={
                "model.safetensors": {
                    "size_bytes": len(self.weights),
                    "sha256": hashlib.sha256(self.weights).hexdigest(),
                }
            },
        )

    def resolve_external_artifact(self, repo_id: str, revision: str, files: tuple[str, ...]):
        assert repo_id == "team/synthetic-test-model"
        assert revision == self.revision
        assert files == ("model.safetensors",)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "model.safetensors").write_bytes(self.weights)
        return self.cache_dir

    def deserialize_model(self, verified_artifact: Path) -> FixtureClassifier:
        assert (verified_artifact / "model.safetensors").read_bytes() == self.weights
        self.deserialized = True
        return FixtureClassifier(self.model_id, self.classes)


def test_external_hub_adapter_runs_through_verified_registry_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentsfer import train as train_module

    monkeypatch.chdir(tmp_path)
    config = load_config(
        env={
            "AGENTSFER__MODELS__CANDIDATES": "lightweight_huggingface",
            "AGENTSFER__MODELS__PRETRAINED_TRAINING_SEEDS": "17",
        }
    )
    train_rows = _split(DataSplit.TRAIN, {"invoice": "train-i", "purchase_order": "train-p"})
    validation_rows = _split(
        DataSplit.VALIDATION, {"invoice": "validation-i", "purchase_order": "validation-p"}
    )
    test_calls = []

    def load_test():
        test_calls.append(True)
        assert adapter.deserialized
        assert list((tmp_path / "registry").glob("v[0-9]*"))
        assert list((tmp_path / "registry" / "model_cards").glob("v*.md"))
        run_files = list((tmp_path / "reports" / "experiments").glob("*.json"))
        assert run_files and json.loads(run_files[0].read_text())["status"] == "succeeded"
        return _split(DataSplit.TEST, {"invoice": "test-i", "purchase_order": "test-p"})

    data = TrainingData(train_rows, validation_rows, load_test, "sha256:cli-fixture")
    adapter = ExternalFixtureAdapter(
        "lightweight_huggingface", config.dataset.categories, tmp_path / "external-cache"
    )
    monkeypatch.setattr(train_module, "load_config", lambda _path: config)
    monkeypatch.setattr(train_module, "_load_training_data", lambda _config: data)
    monkeypatch.setattr(
        train_module,
        "load_default_adapters",
        lambda _config: {"lightweight_huggingface": adapter},
    )

    assert train_module.main(["--campaign-id", "cli-external-1"]) == 0

    assert len(test_calls) == 1
    registry_version = next((tmp_path / "registry").glob("v*"))
    assert not (registry_version / "artifacts").exists()
    final_report = json.loads((tmp_path / "reports" / "final.json").read_text())
    final_run = final_report["campaigns"]["cli-external-1"]
    assert final_run["status"] == "completed"
    assert final_run["selected_registry_version"] == registry_version.name
    assert final_run["evaluation"]["split"] == "test"
    assert final_run["model_load_duration_seconds"] >= 0
    assert (tmp_path / "reports" / "results.csv").is_file()
    tracked_run = next((tmp_path / "reports" / "experiments").glob("*.json"))
    tracked_record = json.loads(tracked_run.read_text(encoding="utf-8"))
    assert tracked_record["registered_model_version"] == registry_version.name
    assert tracked_record["external_model_revision"] == adapter.revision
    card = next((tmp_path / "registry" / "model_cards").glob("v*.md"))
    assert adapter.revision in card.read_text(encoding="utf-8")


def test_training_integrates_tracking_registry_cards_and_never_loads_test(components) -> None:
    config, tracker, registry, cards, tmp_path = components
    train = _split(
        DataSplit.TRAIN,
        {"invoice": "issuer-train-1", "purchase_order": "issuer-train-2"},
    )
    validation = _split(
        DataSplit.VALIDATION,
        {"invoice": "issuer-validation-1", "purchase_order": "issuer-validation-2"},
    )
    test_calls = []

    def load_test():
        test_calls.append(True)
        raise AssertionError("test loader must remain untouched during training/model selection")

    data = TrainingData(train, validation, load_test, "sha256:fixture-dataset")
    adapters = {
        model_id: FixtureAdapter(model_id, config.dataset.categories)
        for model_id in config.models.candidates
    }
    result = TrainingOrchestrator(config, tracker, registry, cards).run(
        data, adapters, seeds=(17, 42), campaign_id="fixture-campaign"
    )

    assert result.selected_model_id in config.models.candidates
    assert result.selection.registry_version in {run.model_version for run in result.runs}
    assert result.selection.run_id in {run.run_id for run in result.runs}
    assert len(result.runs) == len(config.models.candidates) * 2
    assert len(registry.list_versions()) == len(result.runs)
    assert all(run.card_path.is_file() for run in result.runs)
    assert "Library versions:" in result.runs[0].card_path.read_text(encoding="utf-8")
    assert all(
        isinstance(example, TrainingExample)
        for model in adapters.values()
        for classifier in model.models
        for example in classifier.fit_examples
    )
    assert not test_calls
    assert len(list((tmp_path / "runs").glob("*.json"))) == len(result.runs)
    assert (tmp_path / "reports" / "results.csv").is_file()


def test_training_refuses_issuer_overlap_before_any_run(components) -> None:
    config, _, _, _, _ = components
    train = _split(DataSplit.TRAIN, {"invoice": "shared-issuer"})
    validation = _split(DataSplit.VALIDATION, {"invoice": "SHARED-ISSUER"})
    with pytest.raises(TrainingIntegrationError, match="Issuer overlap"):
        TrainingData(train, validation, lambda: None, "dataset")


def test_repeated_seeds_reproduce_standard_random_generators() -> None:
    import numpy as np

    seed_everything(271, deterministic=True)
    first = (random.random(), float(np.random.random()))
    seed_everything(271, deterministic=True)
    second = (random.random(), float(np.random.random()))
    assert first == second


def test_default_adapter_discovery_finds_configured_candidates_without_loading_weights(
    components, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentsfer.models.pretrained import HuggingFaceDocumentClassifier

    config, _, _, _, _ = components
    monkeypatch.setattr(
        HuggingFaceDocumentClassifier,
        "__init__",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("weights initialized")),
    )

    adapters = load_default_adapters(config)

    assert set(adapters) == {
        "majority_class",
        "tfidf_logistic_regression",
        "tfidf_linear_svm",
        "lightweight_huggingface",
    }
    for model_id, adapter in adapters.items():
        assert adapter.model_id == model_id
        assert adapter.artifact_type in {"classical", "huggingface"}
        assert callable(adapter.create_model)
        assert callable(adapter.hyperparameters)
        assert callable(adapter.model_settings)
        assert callable(adapter.save_artifacts)
        assert callable(adapter.deserialize_model)
        assert callable(adapter.resolve_external_artifact)


def test_classical_adapter_runs_through_registry_predictor_and_app(tmp_path: Path) -> None:
    from agentsfer.classical import build_adapter
    from agentsfer.predictor import Predictor
    from app import classify

    config = load_config(env={})
    model_id = "tfidf_logistic_regression"
    adapter = build_adapter(model_id, config)
    training = tuple(
        TrainingExample(f"{label} distinctword{index} transaction record", label)
        for index, label in enumerate(config.dataset.categories)
    )
    validation = tuple(
        TrainingExample(f"{label} validationword{index} transaction", label)
        for index, label in enumerate(config.dataset.categories)
    )
    model = adapter.create_model(seed=271)
    model.fit(training, validation, seed=271)

    fingerprint = "sha256:synthetic-classical-fixture"
    tracker = ExperimentTracker(
        config,
        records_dir=tmp_path / "runs",
        results_path=tmp_path / "reports" / "results.csv",
    )
    run = tracker.start_run(
        model_name=model_id,
        hyperparameters=dict(adapter.hyperparameters(seed=271)),
        random_seed=271,
        dataset_fingerprint=fingerprint,
        library_versions={"scikit-learn": "test-fixture"},
    )
    artifact_mapping = adapter.save_artifacts(model, tmp_path / "model-artifacts")
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    version = registry.register(
        artifacts=artifact_mapping,
        artifact_type=adapter.artifact_type,
        model_name=adapter.model_id,
        experiment_id=run.run_id,
        model_settings=adapter.model_settings(seed=271),
        dataset_fingerprint=fingerprint,
        metrics={"macro_f1": 1.0},
        library_versions={"scikit-learn": "test-fixture"},
    )
    tracker.complete_run(
        run,
        training_metrics={"macro_f1": 1.0},
        validation_metrics={"macro_f1": 1.0},
        training_duration_seconds=0.01,
        library_versions={"scikit-learn": "test-fixture"},
        registered_model_version=version,
    )

    metadata = registry.metadata(version)
    manifest = json.loads((registry.root / version / "manifest.json").read_text())
    registered_artifact = registry.root / version / "artifacts" / "model.joblib"
    expected_digest = hashlib.sha256(registered_artifact.read_bytes()).hexdigest()
    assert metadata["experiment_id"] == run.run_id
    assert metadata["dataset_fingerprint"] == fingerprint
    assert metadata["model_settings"]["model_id"] == model_id
    assert manifest["files"]["model.joblib"]["sha256"] == expected_digest
    tracked = tracker.get_run_record(run.run_id)
    assert tracked["registered_model_version"] == version
    assert tracked["status"] == "succeeded"

    predictor = Predictor.from_environment(
        {
            "AGENTSFER_MODEL_VERSION": version,
            "AGENTSFER_REGISTRY_DIRECTORY": str(registry.root),
            "AGENTSFER_CONFIG": str(Path(__file__).parents[1] / "configs" / "base.yaml"),
        }
    )
    prediction = predictor.predict("invoice distinctword1 transaction record")
    rendered = classify("invoice distinctword1 transaction record", predictor)

    assert prediction.label == "invoice"
    assert rendered.startswith("Suggested label: invoice\nClass probabilities:\n")
    assert "A person should review this suggestion." in rendered


def test_missing_teammate_adapter_has_owner_specific_error(
    components, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _, _, _, _ = components
    monkeypatch.setitem(sys.modules, "agentsfer.classical", None)
    with pytest.raises(TrainingIntegrationError, match="Ibrahim Gebrel"):
        load_default_adapters(config)
