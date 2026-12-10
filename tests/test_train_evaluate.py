"""Training/evaluation integration tests using tiny synthetic documents and doubles."""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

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
    classes = ("invoice",)
    rows = _split(DataSplit.VALIDATION, {"invoice": "issuer-v"})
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
    classes = ("invoice",)
    validation = evaluate_model(
        FixtureClassifier("selected", classes),
        _split(DataSplit.VALIDATION, {"invoice": "issuer-v"}),
        classes,
        warmup_runs=0,
    )
    selection = freeze_validation_selection({"selected": [validation]}, tie_delta=0.01)
    selection = replace(selection, registry_version="v0001", run_id="run-1")
    calls = []

    def loader():
        calls.append(True)
        return _split(DataSplit.TEST, {"invoice": "issuer-t"})

    campaign = FinalEvaluationCampaign("holdout-1", tmp_path / "reports")
    with pytest.raises(EvaluationError, match="does not match"):
        campaign.evaluate_final(
            selection=selection,
            model=FixtureClassifier("unselected", classes),
            loaded_version="v0001",
            test_loader=loader,
            classes=classes,
            warmup_runs=0,
        )
    assert not calls
    campaign.evaluate_final(
        selection=selection,
        model=FixtureClassifier("selected", classes),
        loaded_version="v0001",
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
            model=FixtureClassifier("selected", classes),
            loaded_version="v0001",
            test_loader=loader,
            classes=classes,
            warmup_runs=0,
        )
    assert len(calls) == 1


def test_final_evaluation_rejects_issuer_overlap_and_records_failed_attempt(tmp_path: Path) -> None:
    classes = ("invoice",)
    validation = evaluate_model(
        FixtureClassifier("selected", classes),
        _split(DataSplit.VALIDATION, {"invoice": "issuer-v"}),
        classes,
        warmup_runs=0,
    )
    selection = freeze_validation_selection({"selected": [validation]}, tie_delta=0.01)
    selection = replace(selection, registry_version="v0001", run_id="run-1")
    campaign = FinalEvaluationCampaign("leakage-check", tmp_path / "reports")
    with pytest.raises(EvaluationError, match="Issuer overlap"):
        campaign.evaluate_final(
            selection=selection,
            model=FixtureClassifier("selected", classes),
            loaded_version="v0001",
            test_loader=lambda: _split(DataSplit.TEST, {"invoice": "issuer-v"}),
            classes=classes,
            warmup_runs=0,
            excluded_issuers={"ISSUER-V"},
        )
    with pytest.raises(EvaluationError, match="already been attempted"):
        campaign.evaluate_final(
            selection=selection,
            model=FixtureClassifier("selected", classes),
            loaded_version="v0001",
            test_loader=lambda: _split(DataSplit.TEST, {"invoice": "issuer-t"}),
            classes=classes,
            warmup_runs=0,
        )


def test_training_integrates_tracking_registry_cards_and_never_loads_test(components) -> None:
    config, tracker, registry, cards, tmp_path = components
    train = _split(DataSplit.TRAIN, {"invoice": "issuer-train-1"})
    validation = _split(DataSplit.VALIDATION, {"invoice": "issuer-validation-1"})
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


def test_missing_teammate_adapter_has_owner_specific_error(components) -> None:
    config, _, _, _, _ = components
    with pytest.raises(TrainingIntegrationError, match="Ibrahim Gebrel"):
        load_default_adapters(config)
