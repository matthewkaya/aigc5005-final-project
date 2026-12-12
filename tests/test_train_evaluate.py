"""Training/evaluation integration tests using tiny synthetic documents and doubles."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest
from agentsfer.campaign import CampaignError, ValidationCampaignStore, _safe_card_path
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
    heldout_evaluation_identity,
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


def test_training_data_loader_normalizes_duplicate_module_contract(monkeypatch):
    """The documented ``python -m`` entry point may load TrainingData twice."""
    from agentsfer import train as train_module

    config = load_config(env={})
    train_rows = _split(DataSplit.TRAIN, {"invoice": "train-issuer"})
    validation_rows = _split(DataSplit.VALIDATION, {"invoice": "validation-issuer"})
    foreign_type_data = types.SimpleNamespace(
        train=train_rows,
        validation=validation_rows,
        load_test=lambda: pytest.fail("training loader must not access held-out data"),
        dataset_fingerprint="sha256:duplicate-module-fixture",
    )
    data_module = types.ModuleType("agentsfer.data")
    data_module.load_training_data = lambda _config, _seed: foreign_type_data
    monkeypatch.setitem(sys.modules, "agentsfer.data", data_module)

    result = train_module._load_training_data(config)

    assert type(result) is TrainingData
    assert result.train is train_rows
    assert result.validation is validation_rows
    assert result.dataset_fingerprint == "sha256:duplicate-module-fixture"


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


def _synthetic_test_split(config):
    records = []
    for label in config.dataset.categories:
        for index in range(config.dataset.target_rows_per_category[DataSplit.TEST]):
            records.append(
                DocumentRecord(
                    doc_id=f"test-{label}-{index}",
                    split=DataSplit.TEST,
                    document_type=label,
                    locale="en",
                    company=f"heldout-{label}-{index}",
                    source="synthetic",
                    file_content=f"label={label}; synthetic test body {index}",
                )
            )
    return DatasetSplit(DataSplit.TEST, tuple(records))


def _build_completed_campaign(
    tmp_path: Path,
    campaign_id: str,
    model_id: str = "majority_class",
    *,
    reports_dir: Path | None = None,
):
    config = load_config(
        env={
            "AGENTSFER__MODELS__CANDIDATES": model_id,
            "AGENTSFER__MODELS__PRETRAINED_TRAINING_SEEDS": "17",
            "AGENTSFER__EVALUATION__WARMUP_RUNS": "1",
        }
    )
    reports_dir = reports_dir or tmp_path / "reports"
    tracker = ExperimentTracker(
        config,
        records_dir=reports_dir / "experiments",
        results_path=reports_dir / "results.csv",
    )
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    cards = ModelCardGenerator(
        config, registry, tracker, output_dir=tmp_path / "registry" / "model_cards"
    )
    labels = config.dataset.categories
    train = _split(DataSplit.TRAIN, {label: f"train-{label}" for label in labels})
    validation = _split(DataSplit.VALIDATION, {label: f"validation-{label}" for label in labels})
    data = TrainingData(
        train,
        validation,
        lambda: pytest.fail("validation-only campaign invoked held-out test loader"),
        "sha256:synthetic-development-fixture",
    )
    adapter = FixtureAdapter(model_id, labels)
    result = TrainingOrchestrator(config, tracker, registry, cards).run(
        data, {model_id: adapter}, campaign_id=campaign_id
    )
    return {
        "config": config,
        "tracker": tracker,
        "registry": registry,
        "cards": cards,
        "data": data,
        "adapter": adapter,
        "result": result,
        "reports_dir": reports_dir,
        "store": ValidationCampaignStore(reports_dir),
    }


def _evaluate_campaign(bundle, *, campaign_id: str | None = None, test_loader=None):
    campaign_id = campaign_id or bundle["result"].campaign_id
    return FinalEvaluationCampaign(
        campaign_id,
        bundle["reports_dir"],
        heldout_evaluation_identity(bundle["config"]),
    ).evaluate_final(
        campaign_store=bundle["store"],
        config=bundle["config"],
        tracker=bundle["tracker"],
        registry=bundle["registry"],
        cards=bundle["cards"],
        dataset_fingerprint=bundle["data"].dataset_fingerprint,
        adapters={bundle["adapter"].model_id: bundle["adapter"]},
        test_loader=test_loader or (lambda: _synthetic_test_split(bundle["config"])),
        classes=bundle["config"].dataset.categories,
        warmup_runs=0,
        excluded_issuers=bundle["data"].development_issuers,
        excluded_document_ids=bundle["data"].development_document_ids,
    )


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


def test_validation_only_campaign_freezes_verified_selection_without_test_access(
    tmp_path: Path,
) -> None:
    bundle = _build_completed_campaign(tmp_path, "validation-only")
    assert bundle["result"].selection.model_id == "majority_class"
    assert bundle["result"].selection.run_id
    assert not bundle["result"].final_evaluation
    frozen = bundle["store"].load_completed(
        "validation-only",
        config=bundle["config"],
        tracker=bundle["tracker"],
        registry=bundle["registry"],
        cards=bundle["cards"],
        dataset_fingerprint=bundle["data"].dataset_fingerprint,
    )
    assert frozen.registry_version == bundle["result"].selection.registry_version
    assert frozen.evidence_sha256


def test_completed_campaign_card_evidence_cannot_be_mutated(tmp_path: Path) -> None:
    bundle = _build_completed_campaign(tmp_path, "immutable-card-evidence")
    campaign_path = bundle["store"].path_for("immutable-card-evidence")
    before = campaign_path.read_bytes()
    run = bundle["tracker"].list_campaign_runs("immutable-card-evidence")[0]
    version = run["registered_model_version"]
    card_path = bundle["cards"].output_dir / f"{version}.md"
    card_content = card_path.read_text(encoding="utf-8")
    with pytest.raises(CampaignError, match="incomplete campaign"):
        bundle["store"].mark_card_failed(
            "immutable-card-evidence", run["run_id"], RuntimeError("late card error")
        )
    with pytest.raises(CampaignError, match="incomplete campaign"):
        bundle["store"].mark_card_complete(
            "immutable-card-evidence",
            run["run_id"],
            card_path,
            card_content,
            card_root=bundle["cards"].output_dir,
        )
    assert campaign_path.read_bytes() == before


def test_campaign_card_evidence_survives_repository_relocation(tmp_path: Path) -> None:
    original_root = tmp_path / "original-checkout"
    original_root.mkdir()
    bundle = _build_completed_campaign(original_root, "portable-campaign")
    campaign_path = bundle["store"].path_for("portable-campaign")
    original_record = json.loads(campaign_path.read_text())
    original_version = original_record["runs"][0]["registry_version"]
    assert original_record["runs"][0]["card_path"] == f"{original_version}.md"

    relocated_root = tmp_path / "relocated-checkout"
    shutil.move(original_root, relocated_root)
    tracker = ExperimentTracker(
        bundle["config"],
        records_dir=relocated_root / "reports" / "experiments",
        results_path=relocated_root / "reports" / "results.csv",
    )
    registry = VersionedModelRegistry(bundle["config"], root=relocated_root / "registry")
    cards = ModelCardGenerator(
        bundle["config"], registry, tracker, output_dir=relocated_root / "registry" / "model_cards"
    )
    relocated_store = ValidationCampaignStore(relocated_root / "reports")
    selection = relocated_store.load_completed(
        "portable-campaign",
        config=bundle["config"],
        tracker=tracker,
        registry=registry,
        cards=cards,
        dataset_fingerprint=bundle["data"].dataset_fingerprint,
    )
    assert selection.registry_version == original_version
    assert registry.verify(original_version)


@pytest.mark.parametrize(
    "relative_path",
    ["../outside.md", "nested/../../outside.md", "/outside.md", "nested\\outside.md"],
)
def test_campaign_card_paths_reject_traversal(tmp_path: Path, relative_path: str) -> None:
    with pytest.raises(CampaignError, match="safe relative path"):
        _safe_card_path(relative_path, tmp_path / "model_cards")


def test_final_evaluation_is_single_use_for_heldout_identity_across_campaigns_and_models(
    tmp_path: Path,
) -> None:
    first = _build_completed_campaign(tmp_path, "validation-a", "majority_class")
    initial_model_count = len(first["adapter"].models)
    calls = []

    def loader():
        calls.append(True)
        return _synthetic_test_split(first["config"])

    summary = _evaluate_campaign(first, test_loader=loader)
    assert summary.split is DataSplit.TEST
    assert len(calls) == 1
    assert len(first["adapter"].models) == initial_model_count
    assert (
        first["tracker"].get_run_record(first["result"].selection.run_id)["final_test_metrics"]
        is None
    )
    identity = heldout_evaluation_identity(first["config"])
    gate = first["reports_dir"] / "final_evaluations" / f"{identity.identity_sha256}.json"
    gate_before = gate.read_bytes()
    final_report_path = first["reports_dir"] / "final.json"
    report_before = final_report_path.read_bytes()
    evidence = json.loads(gate.read_text())
    assert evidence["status"] == "COMPLETED"
    assert evidence["attempts"][0]["test_manifest_sha256"]
    report = json.loads((first["reports_dir"] / "final.json").read_text())
    final_campaign = report["campaigns"]["validation-a"]
    campaign_record = json.loads(first["store"].path_for("validation-a").read_text())
    selected = campaign_record["selection"]
    assert final_campaign["selected_model_id"] == selected["model_id"] == "majority_class"
    assert final_campaign["selected_registry_version"] == selected["registry_version"]
    assert final_campaign["selected_run_id"] == selected["run_id"]
    assert final_campaign["validation_campaign_path"] == "campaigns/validation-a.json"
    assert final_campaign["validation_campaign_sha256"] == campaign_record["record_sha256"]
    assert final_campaign["validation_aggregates"] == selected["validation_aggregates"]
    assert final_campaign["validation_results"] == selected["validation_results"]
    assert final_campaign["validation_macro_f1_means"] == selected["validation_means"]
    assert final_campaign["effective_tie_delta"] == selected["tie_delta"]
    assert final_campaign["frozen_selection"]["evidence_sha256"] == campaign_record["record_sha256"]
    tracker_run = first["tracker"].get_run_record(selected["run_id"])
    registry_metadata = first["registry"].metadata(selected["registry_version"])
    assert tracker_run["campaign_id"] == final_campaign["campaign_id"]
    assert registry_metadata["experiment_id"] == selected["run_id"]
    run_evidence = campaign_record["runs"][0]
    assert run_evidence["card_path"] == f"{selected['registry_version']}.md"
    card_path = first["cards"].output_dir / run_evidence["card_path"]
    assert hashlib.sha256(card_path.read_bytes()).hexdigest() == run_evidence["card_sha256"]
    with (first["tracker"].results_path).open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    csv_row = next(row for row in csv_rows if row["run_id"] == selected["run_id"])
    assert csv_row["campaign_id"] == final_campaign["campaign_id"]
    assert csv_row["registered_model_version"] == selected["registry_version"]

    second = _build_completed_campaign(tmp_path, "validation-b", "tfidf_logistic_regression")
    blocked_calls = []
    with pytest.raises(EvaluationError, match="already started"):
        _evaluate_campaign(
            second,
            test_loader=lambda: blocked_calls.append(True),
        )
    assert not blocked_calls
    assert gate.read_bytes() == gate_before
    assert final_report_path.read_bytes() == report_before


def test_final_evaluation_rejects_identity_not_derived_from_pinned_config(
    tmp_path: Path,
) -> None:
    from agentsfer.evaluate import HeldOutEvaluationIdentity

    bundle = _build_completed_campaign(tmp_path, "forged-heldout-identity")
    forged = HeldOutEvaluationIdentity(
        identity_sha256=hashlib.sha256(b"different test policy").hexdigest(),
        policy={"dataset_repository": "synthetic/other"},
    )
    evaluator = FinalEvaluationCampaign("forged-heldout-identity", bundle["reports_dir"], forged)
    calls = []
    with pytest.raises(EvaluationError, match="pinned configured sampling policy"):
        evaluator.evaluate_final(
            campaign_store=bundle["store"],
            config=bundle["config"],
            tracker=bundle["tracker"],
            registry=bundle["registry"],
            cards=bundle["cards"],
            dataset_fingerprint=bundle["data"].dataset_fingerprint,
            adapters={bundle["adapter"].model_id: bundle["adapter"]},
            test_loader=lambda: calls.append(True),
            classes=bundle["config"].dataset.categories,
            warmup_runs=0,
        )
    assert not calls
    assert not (bundle["reports_dir"] / "final_evaluations").exists()


def test_missing_candidate_comparison_is_rejected_before_test_access(tmp_path: Path) -> None:
    config = load_config(
        env={
            "AGENTSFER__MODELS__CANDIDATES": "majority_class,tfidf_logistic_regression",
            "AGENTSFER__MODELS__PRETRAINED_TRAINING_SEEDS": "17",
            "AGENTSFER__EVALUATION__WARMUP_RUNS": "1",
        }
    )
    reports_dir = tmp_path / "reports"
    tracker = ExperimentTracker(
        config, records_dir=reports_dir / "experiments", results_path=reports_dir / "results.csv"
    )
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    cards = ModelCardGenerator(
        config, registry, tracker, output_dir=tmp_path / "registry" / "model_cards"
    )
    labels = config.dataset.categories
    data = TrainingData(
        _split(DataSplit.TRAIN, {label: f"train-{label}" for label in labels}),
        _split(DataSplit.VALIDATION, {label: f"validation-{label}" for label in labels}),
        lambda: pytest.fail("campaign verification must precede test acquisition"),
        "sha256:incomplete-comparison-fixture",
    )
    adapters = {model_id: FixtureAdapter(model_id, labels) for model_id in config.models.candidates}
    result = TrainingOrchestrator(config, tracker, registry, cards).run(
        data, adapters, campaign_id="incomplete-comparison"
    )
    omitted_run = next(
        run
        for run in tracker.list_campaign_runs("incomplete-comparison")
        if run["model_name"] == "tfidf_logistic_regression"
    )
    (tracker.records_dir / f"{omitted_run['run_id']}.json").unlink()
    evaluator = FinalEvaluationCampaign(
        "incomplete-comparison", reports_dir, heldout_evaluation_identity(config)
    )
    calls = []
    with pytest.raises(EvaluationError, match="campaign evidence"):
        evaluator.evaluate_final(
            campaign_store=ValidationCampaignStore(reports_dir),
            config=config,
            tracker=tracker,
            registry=registry,
            cards=cards,
            dataset_fingerprint=data.dataset_fingerprint,
            adapters=adapters,
            test_loader=lambda: calls.append(True),
            classes=labels,
            warmup_runs=0,
        )
    assert result.selection.model_id in config.models.candidates
    assert not calls


def test_validation_only_cli_does_not_call_test_loader(tmp_path: Path, monkeypatch) -> None:
    from agentsfer import train as train_module

    monkeypatch.chdir(tmp_path)
    config = load_config(
        env={
            "AGENTSFER__MODELS__CANDIDATES": "majority_class",
            "AGENTSFER__MODELS__PRETRAINED_TRAINING_SEEDS": "17",
            "AGENTSFER__EVALUATION__WARMUP_RUNS": "1",
        }
    )
    labels = config.dataset.categories
    data = TrainingData(
        _split(DataSplit.TRAIN, {label: f"train-{label}" for label in labels}),
        _split(DataSplit.VALIDATION, {label: f"validation-{label}" for label in labels}),
        lambda: pytest.fail("validation-only CLI touched the test loader"),
        "sha256:cli-validation-fixture",
    )
    monkeypatch.setattr(train_module, "load_config", lambda _path: config)
    monkeypatch.setattr(train_module, "_load_training_data", lambda _config: data)
    monkeypatch.setattr(
        train_module,
        "load_default_adapters",
        lambda _config: {"majority_class": FixtureAdapter("majority_class", labels)},
    )
    assert train_module.main(["--campaign-id", "cli-validation", "--validation-only"]) == 0
    campaign = json.loads((tmp_path / "reports" / "campaigns" / "cli-validation.json").read_text())
    assert campaign["status"] == "completed"
    assert campaign["selection"]["model_id"] == "majority_class"


def test_final_evaluation_cli_reuses_campaign_without_refitting(
    tmp_path: Path, monkeypatch
) -> None:
    from agentsfer import train as train_module

    bundle = _build_completed_campaign(tmp_path, "cli-final-only")
    monkeypatch.chdir(tmp_path)
    calls = []
    data = TrainingData(
        bundle["data"].train,
        bundle["data"].validation,
        lambda: calls.append(True) or _synthetic_test_split(bundle["config"]),
        bundle["data"].dataset_fingerprint,
    )
    model_count = len(bundle["adapter"].models)
    monkeypatch.setattr(train_module, "load_config", lambda _path: bundle["config"])
    monkeypatch.setattr(train_module, "_load_training_data", lambda _config: data)
    monkeypatch.setattr(
        train_module,
        "load_default_adapters",
        lambda _config: {bundle["adapter"].model_id: bundle["adapter"]},
    )
    assert train_module.main(["--campaign-id", "cli-final-only", "--final-evaluation"]) == 0
    assert len(calls) == 1
    assert len(bundle["adapter"].models) == model_count


def test_final_evaluation_rejects_modified_selection_without_test_access(tmp_path: Path) -> None:
    bundle = _build_completed_campaign(tmp_path, "tampered-selection")
    path = bundle["store"].path_for("tampered-selection")
    evidence = json.loads(path.read_text())
    evidence["selection"]["model_id"] = "tfidf_linear_svm"
    path.write_text(json.dumps(evidence))
    calls = []
    with pytest.raises(EvaluationError, match="checksum"):
        _evaluate_campaign(bundle, test_loader=lambda: calls.append(True))
    assert not calls


@pytest.mark.parametrize(
    ("selection_field", "replacement"),
    [("registry_version", "v9999"), ("run_id", "00000000-0000-4000-8000-000000000001")],
)
def test_final_evaluation_rejects_modified_selected_artifact_or_run(
    tmp_path: Path, selection_field: str, replacement: str
) -> None:
    campaign_id = f"tampered-{selection_field}"
    bundle = _build_completed_campaign(tmp_path, campaign_id)
    path = bundle["store"].path_for(campaign_id)
    evidence = json.loads(path.read_text())
    evidence["selection"][selection_field] = replacement
    path.write_text(json.dumps(evidence))
    calls = []
    with pytest.raises(EvaluationError, match="checksum"):
        _evaluate_campaign(bundle, test_loader=lambda: calls.append(True))
    assert not calls


@pytest.mark.parametrize(
    "mismatch", ["dataset", "configuration", "missing-run", "failed-run", "invalid-metrics"]
)
def test_final_evaluation_rejects_invalid_campaign_evidence_before_test_access(
    tmp_path: Path, mismatch: str
) -> None:
    bundle = _build_completed_campaign(tmp_path, f"invalid-{mismatch}")
    data_fingerprint = bundle["data"].dataset_fingerprint
    if mismatch == "dataset":
        data_fingerprint = "sha256:changed-development-data"
    elif mismatch in {"missing-run", "failed-run", "invalid-metrics"}:
        run_path = next((bundle["reports_dir"] / "experiments").glob("*.json"))
        run = json.loads(run_path.read_text())
        if mismatch == "missing-run":
            run_path.unlink()
        else:
            if mismatch == "failed-run":
                run["status"] = "failed"
            else:
                run["validation_metrics"]["macro_f1"] = 1.5
            run_path.write_text(json.dumps(run))
    else:
        bundle["config"] = load_config(
            env={
                "AGENTSFER__MODELS__CANDIDATES": "tfidf_logistic_regression",
                "AGENTSFER__MODELS__PRETRAINED_TRAINING_SEEDS": "17",
                "AGENTSFER__EVALUATION__WARMUP_RUNS": "1",
            }
        )
    calls = []
    evaluator = FinalEvaluationCampaign(
        f"invalid-{mismatch}",
        bundle["reports_dir"],
        heldout_evaluation_identity(bundle["config"]),
    )
    with pytest.raises(EvaluationError):
        evaluator.evaluate_final(
            campaign_store=bundle["store"],
            config=bundle["config"],
            tracker=bundle["tracker"],
            registry=bundle["registry"],
            cards=bundle["cards"],
            dataset_fingerprint=data_fingerprint,
            adapters={bundle["adapter"].model_id: bundle["adapter"]},
            test_loader=lambda: calls.append(True),
            classes=bundle["config"].dataset.categories,
            warmup_runs=0,
        )
    assert not calls


def test_artifact_checksum_failure_prevents_test_access_and_gate_consumption(
    tmp_path: Path,
) -> None:
    bundle = _build_completed_campaign(tmp_path, "tampered-artifact")
    version = bundle["result"].selection.registry_version
    artifact = next((bundle["registry"].root / version / "artifacts").iterdir())
    artifact.chmod(0o644)
    artifact.write_bytes(b"tampered synthetic artifact")
    calls = []
    with pytest.raises(EvaluationError, match="campaign evidence"):
        _evaluate_campaign(bundle, test_loader=lambda: calls.append(True))
    assert not calls
    assert not list((bundle["reports_dir"] / "final_evaluations").glob("*.json"))


def test_pre_access_failure_is_recorded_and_controlled_retry_is_audited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _build_completed_campaign(tmp_path, "retry-safe")
    adapter = bundle["adapter"]
    original_deserializer = adapter.deserialize_model
    monkeypatch.setattr(
        adapter, "deserialize_model", lambda _path: (_ for _ in ()).throw(ValueError())
    )
    calls = []
    with pytest.raises(EvaluationError, match="could not be deserialized"):
        _evaluate_campaign(bundle, test_loader=lambda: calls.append(True))
    identity = heldout_evaluation_identity(bundle["config"])
    ledger = bundle["reports_dir"] / "final_evaluations" / f"{identity.identity_sha256}.json"
    first_state = json.loads(ledger.read_text())
    assert first_state["status"] == "FAILED_PRE_ACCESS"
    assert first_state["attempts"][0]["test_access_started"] is False
    assert not calls

    monkeypatch.setattr(adapter, "deserialize_model", original_deserializer)
    _evaluate_campaign(
        bundle, test_loader=lambda: calls.append(True) or _synthetic_test_split(bundle["config"])
    )
    second_state = json.loads(ledger.read_text())
    assert second_state["status"] == "COMPLETED"
    assert [attempt["status"] for attempt in second_state["attempts"]] == [
        "FAILED_PRE_ACCESS",
        "COMPLETED",
    ]
    assert len(calls) == 1


def test_post_access_failure_fails_closed_across_campaign_ids(tmp_path: Path) -> None:
    first = _build_completed_campaign(tmp_path, "failure-campaign-one")
    calls = []

    def failing_loader():
        calls.append(True)
        raise RuntimeError("synthetic loader failure")

    with pytest.raises(RuntimeError, match="synthetic loader failure"):
        _evaluate_campaign(first, test_loader=failing_loader)
    identity = heldout_evaluation_identity(first["config"])
    ledger = first["reports_dir"] / "final_evaluations" / f"{identity.identity_sha256}.json"
    failure = json.loads(ledger.read_text())
    assert failure["status"] == "FAILED_AFTER_ACCESS"
    assert failure["attempts"][0]["failure_type"] == "RuntimeError"

    second = _build_completed_campaign(tmp_path, "failure-campaign-two")
    blocked_calls = []
    with pytest.raises(EvaluationError, match="already started"):
        _evaluate_campaign(second, test_loader=lambda: blocked_calls.append(True))
    assert len(calls) == 1
    assert not blocked_calls


def test_failure_after_test_acquisition_persists_manifest_before_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentsfer import evaluate as evaluate_module

    bundle = _build_completed_campaign(tmp_path, "failure-after-acquisition")
    test_split = _synthetic_test_split(bundle["config"])
    monkeypatch.setattr(
        evaluate_module,
        "evaluate_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("synthetic predict failure")),
    )
    with pytest.raises(RuntimeError, match="synthetic predict failure"):
        _evaluate_campaign(bundle, test_loader=lambda: test_split)
    identity = heldout_evaluation_identity(bundle["config"])
    ledger = bundle["reports_dir"] / "final_evaluations" / f"{identity.identity_sha256}.json"
    state = json.loads(ledger.read_text())
    assert state["status"] == "FAILED_AFTER_ACCESS"
    assert state["attempts"][0]["stage"] == "failure_after_test_access"
    assert state["attempts"][0]["failure_stage"] == "test_subset_acquired"
    assert state["attempts"][0]["test_manifest_sha256"]
    assert state["attempts"][0]["test_subset_count"] == len(test_split.records)


@pytest.mark.parametrize("overlap", ["issuer", "document_id"])
def test_final_evaluation_rejects_heldout_split_overlap_after_acquisition(
    tmp_path: Path, overlap: str
) -> None:
    bundle = _build_completed_campaign(tmp_path, f"heldout-overlap-{overlap}")
    test_split = _synthetic_test_split(bundle["config"])
    records = list(test_split.records)
    if overlap == "issuer":
        records[0] = replace(records[0], company=next(iter(bundle["data"].development_issuers)))
    else:
        records[0] = replace(records[0], doc_id=next(iter(bundle["data"].development_document_ids)))
    contaminated = DatasetSplit(DataSplit.TEST, tuple(records))
    evaluator = FinalEvaluationCampaign(
        f"heldout-overlap-{overlap}",
        bundle["reports_dir"],
        heldout_evaluation_identity(bundle["config"]),
    )
    with pytest.raises(EvaluationError, match="overlap"):
        evaluator.evaluate_final(
            campaign_store=bundle["store"],
            config=bundle["config"],
            tracker=bundle["tracker"],
            registry=bundle["registry"],
            cards=bundle["cards"],
            dataset_fingerprint=bundle["data"].dataset_fingerprint,
            adapters={bundle["adapter"].model_id: bundle["adapter"]},
            test_loader=lambda: contaminated,
            classes=bundle["config"].dataset.categories,
            warmup_runs=0,
            excluded_issuers=bundle["data"].development_issuers,
            excluded_document_ids=bundle["data"].development_document_ids,
        )
    identity = heldout_evaluation_identity(bundle["config"])
    ledger = bundle["reports_dir"] / "final_evaluations" / f"{identity.identity_sha256}.json"
    state = json.loads(ledger.read_text())
    assert state["status"] == "FAILED_AFTER_ACCESS"
    assert state["attempts"][0]["test_manifest_sha256"]


def test_completed_metrics_can_recover_missing_report_without_reevaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentsfer import evaluate as evaluate_module

    reports_dir = tmp_path / "custom-report-directory"
    bundle = _build_completed_campaign(tmp_path, "report-recovery", reports_dir=reports_dir)
    calls = []
    real_update = evaluate_module._update_final_report
    monkeypatch.setattr(
        evaluate_module,
        "_update_final_report",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("synthetic report write failure")),
    )
    with pytest.raises(OSError, match="synthetic report write failure"):
        _evaluate_campaign(
            bundle,
            test_loader=lambda: calls.append(True) or _synthetic_test_split(bundle["config"]),
        )
    assert len(calls) == 1
    assert not (bundle["reports_dir"] / "final.json").exists()
    gate_files = list((bundle["reports_dir"] / "final_evaluations").glob("*.json"))
    assert len(gate_files) == 1
    assert json.loads(gate_files[0].read_text())["status"] == "COMPLETED"

    monkeypatch.setattr(evaluate_module, "_update_final_report", real_update)
    from agentsfer import train as train_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train_module, "load_config", lambda _path: bundle["config"])
    monkeypatch.setattr(train_module, "ExperimentTracker", lambda _config: bundle["tracker"])
    monkeypatch.setattr(
        train_module,
        "_load_training_data",
        lambda _config: pytest.fail("final report recovery must not load any dataset split"),
    )
    assert train_module.main(["--recover-final-report"]) == 0
    report = json.loads((bundle["reports_dir"] / "final.json").read_text())["campaigns"][
        "report-recovery"
    ]
    assert report["status"] == "completed"
    assert len(calls) == 1
    assert not (tmp_path / "reports" / "final.json").exists()
    final_json = json.loads((bundle["reports_dir"] / "final.json").read_text())
    assert len(final_json["campaigns"]) == 1


def test_incomplete_candidate_campaign_never_receives_frozen_selection(tmp_path: Path) -> None:
    config = load_config(
        env={
            "AGENTSFER__MODELS__CANDIDATES": "majority_class",
            "AGENTSFER__MODELS__PRETRAINED_TRAINING_SEEDS": "17",
            "AGENTSFER__EVALUATION__WARMUP_RUNS": "1",
        }
    )
    reports_dir = tmp_path / "reports"
    tracker = ExperimentTracker(
        config, records_dir=reports_dir / "experiments", results_path=reports_dir / "results.csv"
    )
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    cards = ModelCardGenerator(
        config, registry, tracker, output_dir=tmp_path / "registry" / "model_cards"
    )

    class FailingAdapter(FixtureAdapter):
        def create_model(self, *, seed: int):
            model = super().create_model(seed=seed)

            def fail_fit(_training, _validation, *, seed: int) -> None:
                raise RuntimeError("synthetic fit failure")

            model.fit = fail_fit
            return model

    labels = config.dataset.categories
    data = TrainingData(
        _split(DataSplit.TRAIN, {label: f"train-{label}" for label in labels}),
        _split(DataSplit.VALIDATION, {label: f"validation-{label}" for label in labels}),
        lambda: pytest.fail("failed validation campaign accessed test"),
        "sha256:incomplete-campaign-data",
    )
    with pytest.raises(RuntimeError, match="synthetic fit failure"):
        TrainingOrchestrator(config, tracker, registry, cards).run(
            data,
            {"majority_class": FailingAdapter("majority_class", labels)},
            campaign_id="incomplete-candidate",
        )
    record = json.loads((reports_dir / "campaigns" / "incomplete-candidate.json").read_text())
    assert record["status"] == "training_failed"
    assert record["selection"] is None


def test_interrupted_campaign_preserves_completed_runs_but_cannot_be_selected(
    tmp_path: Path,
) -> None:
    config = load_config(
        env={
            "AGENTSFER__MODELS__CANDIDATES": "majority_class,tfidf_logistic_regression",
            "AGENTSFER__MODELS__PRETRAINED_TRAINING_SEEDS": "17",
            "AGENTSFER__EVALUATION__WARMUP_RUNS": "1",
        }
    )
    reports_dir = tmp_path / "reports"
    tracker = ExperimentTracker(
        config, records_dir=reports_dir / "experiments", results_path=reports_dir / "results.csv"
    )
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    cards = ModelCardGenerator(
        config, registry, tracker, output_dir=tmp_path / "registry" / "model_cards"
    )
    labels = config.dataset.categories
    data = TrainingData(
        _split(DataSplit.TRAIN, {label: f"train-{label}" for label in labels}),
        _split(DataSplit.VALIDATION, {label: f"validation-{label}" for label in labels}),
        lambda: pytest.fail("interrupted validation campaign accessed held-out data"),
        "sha256:interrupted-campaign-fixture",
    )

    class InterruptedAdapter(FixtureAdapter):
        def create_model(self, *, seed: int):
            raise KeyboardInterrupt("synthetic process interruption")

    adapters = {
        "majority_class": FixtureAdapter("majority_class", labels),
        "tfidf_logistic_regression": InterruptedAdapter("tfidf_logistic_regression", labels),
    }
    with pytest.raises(KeyboardInterrupt, match="synthetic process interruption"):
        TrainingOrchestrator(config, tracker, registry, cards).run(
            data, adapters, campaign_id="interrupted-campaign"
        )

    campaign = ValidationCampaignStore(reports_dir)
    record = json.loads(campaign.path_for("interrupted-campaign").read_text())
    completed_runs = [
        run
        for run in tracker.list_campaign_runs("interrupted-campaign")
        if run["status"] == "succeeded"
    ]
    assert record["status"] == "running"
    assert record["selection"] is None
    assert len(record["runs"]) == 1
    assert len(completed_runs) == 1
    version = completed_runs[0]["registered_model_version"]
    assert registry.verify(version)
    with pytest.raises(CampaignError, match="not complete"):
        campaign.load_completed(
            "interrupted-campaign",
            config=config,
            tracker=tracker,
            registry=registry,
            cards=cards,
            dataset_fingerprint=data.dataset_fingerprint,
        )


def test_stale_evaluation_lock_fails_closed_before_test_access(tmp_path: Path) -> None:
    bundle = _build_completed_campaign(tmp_path, "stale-lock")
    identity = heldout_evaluation_identity(bundle["config"])
    ledger = bundle["reports_dir"] / "final_evaluations" / f"{identity.identity_sha256}.json"
    lock = ledger.with_suffix(".lock")
    ledger.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("synthetic stale lock")
    calls = []
    with pytest.raises(EvaluationError, match="interrupted lock"):
        _evaluate_campaign(bundle, test_loader=lambda: calls.append(True))
    assert not calls
    assert lock.exists()


def test_concurrent_evaluation_authorization_allows_only_one_loader(tmp_path: Path) -> None:
    bundle = _build_completed_campaign(tmp_path, "concurrent-evaluation")
    entered_loader = Event()
    release_loader = Event()
    calls = []

    def loader():
        calls.append(True)
        entered_loader.set()
        assert release_loader.wait(timeout=5)
        return _synthetic_test_split(bundle["config"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_evaluate_campaign, bundle, test_loader=loader)
        assert entered_loader.wait(timeout=5)
        second = pool.submit(
            _evaluate_campaign,
            bundle,
            campaign_id="concurrent-evaluation",
            test_loader=lambda: calls.append(True),
        )
        with pytest.raises(EvaluationError, match="already active"):
            second.result(timeout=5)
        release_loader.set()
        assert first.result(timeout=10).split is DataSplit.TEST
    assert len(calls) == 1


@pytest.mark.parametrize("precreate_card", [False, True])
def test_model_card_failure_preserves_run_and_recovers_without_retraining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, precreate_card: bool
) -> None:
    config = load_config(
        env={
            "AGENTSFER__MODELS__CANDIDATES": "majority_class",
            "AGENTSFER__MODELS__PRETRAINED_TRAINING_SEEDS": "17",
            "AGENTSFER__EVALUATION__WARMUP_RUNS": "1",
        }
    )
    reports_dir = tmp_path / "reports"
    tracker = ExperimentTracker(
        config, records_dir=reports_dir / "experiments", results_path=reports_dir / "results.csv"
    )
    registry = VersionedModelRegistry(config, root=tmp_path / "registry")
    cards = ModelCardGenerator(
        config, registry, tracker, output_dir=tmp_path / "registry" / "model_cards"
    )
    adapter = FixtureAdapter("majority_class", config.dataset.categories)
    labels = config.dataset.categories
    data = TrainingData(
        _split(DataSplit.TRAIN, {label: f"train-{label}" for label in labels}),
        _split(DataSplit.VALIDATION, {label: f"validation-{label}" for label in labels}),
        lambda: pytest.fail("validation-only training accessed test"),
        "sha256:card-recovery-data",
    )
    real_generate = cards.generate
    monkeypatch.setattr(cards, "generate", lambda _version: (_ for _ in ()).throw(OSError()))
    with pytest.raises(TrainingIntegrationError, match="card recovery"):
        TrainingOrchestrator(config, tracker, registry, cards).run(
            data, {adapter.model_id: adapter}, campaign_id="card-recovery"
        )
    run = tracker.list_campaign_runs("card-recovery")[0]
    version = run["registered_model_version"]
    assert run["status"] == "succeeded"
    assert registry.verify(version)
    assert len(adapter.models) == 1
    campaign_path = ValidationCampaignStore(reports_dir).path_for("card-recovery")
    assert json.loads(campaign_path.read_text())["status"] == "card_recovery_required"

    monkeypatch.setattr(cards, "generate", real_generate)
    card_path = cards.output_dir / f"{version}.md"
    prior_card_digest = None
    if precreate_card:
        real_generate(version)
        prior_card_digest = hashlib.sha256(card_path.read_bytes()).hexdigest()
    from agentsfer import train as train_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train_module, "load_config", lambda _path: config)
    monkeypatch.setattr(
        train_module,
        "_load_training_data",
        lambda _config: pytest.fail("card recovery must not reacquire development data"),
    )
    assert train_module.main(["--campaign-id", "card-recovery", "--recover-cards"]) == 0
    selection = ValidationCampaignStore(reports_dir).load_completed(
        "card-recovery",
        config=config,
        tracker=tracker,
        registry=registry,
        cards=cards,
        dataset_fingerprint=data.dataset_fingerprint,
    )
    assert selection.registry_version == version
    assert selection.run_id == run["run_id"]
    assert len(adapter.models) == 1
    assert card_path.is_file()
    if prior_card_digest is not None:
        assert hashlib.sha256(card_path.read_bytes()).hexdigest() == prior_card_digest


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
        return _synthetic_test_split(config)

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

    assert train_module.main(["--campaign-id", "cli-external-1", "--end-to-end"]) == 0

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
    assert rendered.startswith("Suggested label: invoice\nClass scores:\n")
    assert "A person should review this suggestion." in rendered


def test_missing_teammate_adapter_has_owner_specific_error(
    components, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _, _, _, _ = components
    monkeypatch.setitem(sys.modules, "agentsfer.classical", None)
    with pytest.raises(TrainingIntegrationError, match="Ibrahim Gebrel"):
        load_default_adapters(config)
