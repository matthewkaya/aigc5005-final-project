"""Reproducible training orchestration for injected baseline/classical/HF adapters."""

from __future__ import annotations

import argparse
import importlib
import json
import random
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agentsfer.card import ModelCardGenerator
from agentsfer.config import AppConfig, load_config
from agentsfer.contracts import DatasetSplit, DataSplit, TextClassifier
from agentsfer.evaluate import (
    EvaluationSummary,
    FinalEvaluationCampaign,
    FrozenSelection,
    aggregate_metrics,
    evaluate_model,
    freeze_validation_selection,
)
from agentsfer.registry import VersionedModelRegistry
from agentsfer.tracking import ExperimentTracker, TrackingError


class TrainingIntegrationError(RuntimeError):
    """Raised for unavailable teammate adapters or invalid integration outputs."""


@dataclass(frozen=True, slots=True)
class ExternalHubArtifact:
    """Hub-only artifact descriptor; weight bytes are not duplicated in the registry."""

    repo_id: str
    revision: str
    files: Mapping[str, Mapping[str, Any]]


@dataclass(frozen=True, slots=True)
class TrainingData:
    """Train/validation data and a lazy test loader; test is not fetched for training."""

    train: DatasetSplit
    validation: DatasetSplit
    load_test: Callable[[], DatasetSplit]
    dataset_fingerprint: str

    def __post_init__(self) -> None:
        if (
            self.train.name is not DataSplit.TRAIN
            or self.validation.name is not DataSplit.VALIDATION
        ):
            raise TrainingIntegrationError(
                "TrainingData requires official train and validation splits"
            )
        if not callable(self.load_test):
            raise TrainingIntegrationError("load_test must be a lazy zero-argument callable")
        if not self.dataset_fingerprint or any(char.isspace() for char in self.dataset_fingerprint):
            raise TrainingIntegrationError(
                "dataset_fingerprint must be a non-empty stable identifier"
            )
        train_issuers = {row.company.strip().casefold() for row in self.train.records}
        validation_issuers = {row.company.strip().casefold() for row in self.validation.records}
        if train_issuers & validation_issuers:
            raise TrainingIntegrationError("Issuer overlap detected between train and validation")
        train_ids = {row.doc_id for row in self.train.records}
        validation_ids = {row.doc_id for row in self.validation.records}
        if train_ids & validation_ids:
            raise TrainingIntegrationError(
                "Document ID overlap detected between train and validation"
            )

    @property
    def development_issuers(self) -> frozenset[str]:
        """Normalized issuers whose documents must not appear in the held-out test set."""

        return frozenset(
            record.company.strip().casefold()
            for record in (*self.train.records, *self.validation.records)
        )

    @property
    def development_document_ids(self) -> frozenset[str]:
        """Document IDs reserved to train/validation and forbidden in test."""

        return frozenset(
            record.doc_id for record in (*self.train.records, *self.validation.records)
        )


class TrainingAdapter(Protocol):
    """Member-owned implementation boundary for each configured model candidate.

    Ibrahim's ``agentsfer.classical.build_adapter(model_id, config)`` supplies the
    baseline and classical candidates. Stebin's
    ``agentsfer.models.pretrained.build_adapter(model_id, config)`` supplies HF.
    """

    @property
    def model_id(self) -> str: ...

    @property
    def artifact_type(self) -> str: ...

    def create_model(self, *, seed: int) -> TextClassifier: ...

    def hyperparameters(self, *, seed: int) -> Mapping[str, Any]: ...

    def model_settings(self, *, seed: int) -> Mapping[str, Any]: ...

    def save_artifacts(
        self, model: TextClassifier, directory: Path
    ) -> Mapping[str, str | Path] | ExternalHubArtifact: ...

    def deserialize_model(self, verified_artifact: Path) -> TextClassifier: ...

    def resolve_external_artifact(
        self, repo_id: str, revision: str, files: tuple[str, ...]
    ) -> str | Path: ...


@dataclass(frozen=True, slots=True)
class TrainedRun:
    model_id: str
    seed: int
    run_id: str
    model_version: str
    card_path: Path
    training: EvaluationSummary
    validation: EvaluationSummary
    training_duration_seconds: float


@dataclass(frozen=True, slots=True)
class TrainingCampaignResult:
    campaign_id: str
    runs: tuple[TrainedRun, ...]
    aggregates: Mapping[str, Mapping[str, Mapping[str, float]]]
    selection: FrozenSelection
    final_evaluation: EvaluationSummary | None = None

    @property
    def selected_model_id(self) -> str:
        return self.selection.model_id


def seed_everything(seed: int, *, deterministic: bool = True) -> None:
    """Set standard library, NumPy, and installed torch random seeds reproducibly."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise TrainingIntegrationError("seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return
    torch.manual_seed(seed)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(deterministic)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic


def load_default_adapters(config: AppConfig) -> dict[str, TrainingAdapter]:
    """Load team-owned factories using the documented module/function signatures."""

    adapters: dict[str, TrainingAdapter] = {}
    providers = (
        ("agentsfer.classical", "Ibrahim Gebrel (baseline and classical models)"),
        ("agentsfer.models.pretrained", "Stebin George (pretrained model)"),
    )
    for module_name, owner in providers:
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise TrainingIntegrationError(
                f"Missing teammate module {module_name}; {owner} must provide it. "
                "Use injected adapters for tests."
            ) from exc
        factory = getattr(module, "build_adapter", None)
        if not callable(factory):
            raise TrainingIntegrationError(
                f"{module_name} must expose build_adapter(model_id, config)"
            )
        model_ids = (
            set(config.models.candidates)
            & {"majority_class", "tfidf_logistic_regression", "tfidf_linear_svm"}
            if module_name == "agentsfer.classical"
            else set(config.models.candidates) & {"lightweight_huggingface"}
        )
        for model_id in sorted(model_ids):
            try:
                adapter = factory(model_id, config)
            except Exception as exc:
                raise TrainingIntegrationError(
                    f"{module_name}.build_adapter failed for {model_id}"
                ) from exc
            if getattr(adapter, "model_id", None) != model_id:
                raise TrainingIntegrationError(
                    f"Adapter factory returned the wrong model_id for {model_id}"
                )
            adapters[model_id] = adapter
    missing = set(config.models.candidates) - adapters.keys()
    if missing:
        raise TrainingIntegrationError(
            f"No training adapters supplied for: {', '.join(sorted(missing))}"
        )
    return adapters


class TrainingOrchestrator:
    """Train configured adapters, select on validation, register and generate model cards."""

    def __init__(
        self,
        config: AppConfig,
        tracker: ExperimentTracker,
        registry: VersionedModelRegistry,
        cards: ModelCardGenerator,
    ) -> None:
        self.config = config
        self.tracker = tracker
        self.registry = registry
        self.cards = cards

    def run(
        self,
        data: TrainingData,
        adapters: Mapping[str, TrainingAdapter],
        *,
        seeds: Sequence[int] | None = None,
        campaign_id: str = "training",
        final_test: bool = False,
    ) -> TrainingCampaignResult:
        selected_seeds = tuple(
            self.config.models.pretrained_training_seeds if seeds is None else seeds
        )
        if not selected_seeds or len(set(selected_seeds)) != len(selected_seeds):
            raise TrainingIntegrationError("seeds must be a non-empty sequence of unique integers")
        if any(
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
            for seed in selected_seeds
        ):
            raise TrainingIntegrationError("seeds must be non-negative integers")
        missing = set(self.config.models.candidates) - adapters.keys()
        if missing:
            raise TrainingIntegrationError(f"Missing adapters for: {', '.join(sorted(missing))}")
        if not campaign_id or any(
            char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for char in campaign_id
        ):
            raise TrainingIntegrationError(
                "campaign_id must contain only letters, digits, hyphens, or underscores"
            )

        classes = self.config.dataset.categories
        training_examples = data.train.training_examples()
        validation_examples = data.validation.training_examples()
        trained: list[TrainedRun] = []
        validation_by_model: dict[str, list[EvaluationSummary]] = {}
        for model_id in self.config.models.candidates:
            adapter = adapters[model_id]
            if adapter.model_id != model_id:
                raise TrainingIntegrationError(f"Adapter model_id mismatch for {model_id}")
            if adapter.artifact_type not in {"classical", "huggingface", "huggingface_external"}:
                raise TrainingIntegrationError(f"Unsupported artifact_type from adapter {model_id}")
            for method_name in (
                "create_model",
                "hyperparameters",
                "model_settings",
                "save_artifacts",
                "deserialize_model",
            ):
                if not callable(getattr(adapter, method_name, None)):
                    raise TrainingIntegrationError(
                        f"{model_id} adapter must implement {method_name}(...)"
                    )
            if adapter.artifact_type == "huggingface_external" and not callable(
                getattr(adapter, "resolve_external_artifact", None)
            ):
                raise TrainingIntegrationError(
                    f"{model_id} external adapter must implement "
                    "resolve_external_artifact(repo_id, revision, files)"
                )
            for seed in selected_seeds:
                seed_everything(
                    seed, deterministic=self.config.reproducibility.deterministic_algorithms
                )
                hyperparameters = dict(adapter.hyperparameters(seed=seed))
                model_settings = dict(adapter.model_settings(seed=seed))
                handle = self.tracker.start_run(
                    model_name=model_id,
                    hyperparameters=hyperparameters,
                    random_seed=seed,
                    dataset_fingerprint=data.dataset_fingerprint,
                )
                try:
                    library_versions = self.tracker.get_run_record(handle.run_id)[
                        "library_versions"
                    ]
                    model = adapter.create_model(seed=seed)
                    if not isinstance(model, TextClassifier):
                        raise TrainingIntegrationError(
                            f"{model_id} does not implement TextClassifier"
                        )
                    started = time.perf_counter()
                    model.fit(training_examples, validation_examples, seed=seed)
                    fit_seconds = time.perf_counter() - started
                    training_result = evaluate_model(
                        model, data.train, classes, measure_latency=False
                    )
                    validation_result = evaluate_model(
                        model,
                        data.validation,
                        classes,
                        warmup_runs=self.config.evaluation.warmup_runs,
                    )
                    with tempfile.TemporaryDirectory(prefix="agentsfer-model-") as temporary:
                        saved_artifacts = adapter.save_artifacts(model, Path(temporary))
                        external_revision = None
                        registration_metadata = {
                            "model_name": model_id,
                            "experiment_id": handle.run_id,
                            "model_settings": model_settings,
                            "dataset_fingerprint": data.dataset_fingerprint,
                            "metrics": validation_result.metrics,
                            "library_versions": library_versions,
                        }
                        if isinstance(saved_artifacts, ExternalHubArtifact):
                            if adapter.artifact_type != "huggingface_external":
                                raise TrainingIntegrationError(
                                    "ExternalHubArtifact requires "
                                    "artifact_type='huggingface_external'"
                                )
                            version = self.registry.register_external_huggingface(
                                repo_id=saved_artifacts.repo_id,
                                revision=saved_artifacts.revision,
                                files=saved_artifacts.files,
                                **registration_metadata,
                            )
                            external_revision = saved_artifacts.revision
                        else:
                            artifact_paths = dict(saved_artifacts)
                            if not artifact_paths:
                                raise TrainingIntegrationError(
                                    f"{model_id} saved no model artifacts"
                                )
                            if adapter.artifact_type == "huggingface_external":
                                raise TrainingIntegrationError(
                                    "External Hugging Face adapters must return ExternalHubArtifact"
                                )
                            version = self.registry.register(
                                artifacts=artifact_paths,
                                artifact_type=adapter.artifact_type,
                                **registration_metadata,
                            )
                    self.tracker.complete_run(
                        handle,
                        training_metrics=training_result.metrics,
                        validation_metrics=validation_result.metrics,
                        training_duration_seconds=fit_seconds,
                        registered_model_version=version,
                        external_model_revision=external_revision,
                    )
                    card_path = self.cards.generate(version)
                    run = TrainedRun(
                        model_id=model_id,
                        seed=seed,
                        run_id=handle.run_id,
                        model_version=version,
                        card_path=card_path,
                        training=training_result,
                        validation=validation_result,
                        training_duration_seconds=fit_seconds,
                    )
                    trained.append(run)
                    validation_by_model.setdefault(model_id, []).append(validation_result)
                except Exception as exc:
                    try:
                        self.tracker.fail_run(handle, exc)
                    except TrackingError:
                        pass
                    raise
        selection = freeze_validation_selection(
            validation_by_model, tie_delta=self.config.evaluation.effective_tie_delta
        )
        candidate_runs = [run for run in trained if run.model_id == selection.model_id]
        best_score = max(run.validation.metrics["macro_f1"] for run in candidate_runs)
        effective_ties = [
            run
            for run in candidate_runs
            if best_score - run.validation.metrics["macro_f1"]
            <= self.config.evaluation.effective_tie_delta
        ]
        representative = min(
            effective_ties,
            key=lambda run: (
                run.validation.latency.p95_ms
                if run.validation.latency is not None
                else float("inf"),
                run.seed,
            ),
        )
        selection = replace(
            selection,
            registry_version=representative.model_version,
            run_id=representative.run_id,
        )
        final_result = None
        if final_test:
            final_adapter = adapters[selection.model_id]
            external_resolver = None
            selected_metadata = self.registry.metadata(selection.registry_version)
            if selected_metadata.get("artifact_type") == "huggingface_external":
                resolver = getattr(final_adapter, "resolve_external_artifact", None)
                if not callable(resolver):
                    raise TrainingIntegrationError(
                        "External Hugging Face adapter must implement "
                        "resolve_external_artifact(repo_id, revision, files)"
                    )
                external_resolver = resolver
            deserializer = getattr(final_adapter, "deserialize_model", None)
            if not callable(deserializer):
                raise TrainingIntegrationError(
                    f"{selection.model_id} adapter must implement deserialize_model(verified_path)"
                )
            final_result = FinalEvaluationCampaign(
                campaign_id, reports_dir=self.tracker.results_path.parent
            ).evaluate_final(
                selection=selection,
                registry=self.registry,
                deserializer=deserializer,
                external_resolver=external_resolver,
                test_loader=data.load_test,
                classes=classes,
                warmup_runs=self.config.evaluation.warmup_runs,
                excluded_issuers=data.development_issuers,
                excluded_document_ids=data.development_document_ids,
            )
        return TrainingCampaignResult(
            campaign_id=campaign_id,
            runs=tuple(trained),
            aggregates={
                model_id: aggregate_metrics(values)
                for model_id, values in validation_by_model.items()
            },
            selection=selection,
            final_evaluation=final_result,
        )


def _load_training_data(config: AppConfig) -> TrainingData:
    try:
        module = importlib.import_module("agentsfer.data")
    except ImportError as exc:
        raise TrainingIntegrationError(
            "Missing Ibrahim Gebrel's agentsfer.data module. It must expose "
            "load_training_data(config, sampling_seed) -> TrainingData with a "
            "lazy load_test callable."
        ) from exc
    loader = getattr(module, "load_training_data", None)
    if not callable(loader):
        raise TrainingIntegrationError(
            "agentsfer.data must expose load_training_data(config, sampling_seed) -> TrainingData"
        )
    data = loader(config, config.project.random_seed)
    if not isinstance(data, TrainingData):
        raise TrainingIntegrationError("agentsfer.data loader must return TrainingData")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and compare Agentsfer document classifiers")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--campaign-id", default="training")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    data = _load_training_data(config)
    adapters = load_default_adapters(config)
    tracker = ExperimentTracker(config)
    registry = VersionedModelRegistry(config)
    cards = ModelCardGenerator(config, registry, tracker)
    result = TrainingOrchestrator(config, tracker, registry, cards).run(
        data, adapters, campaign_id=args.campaign_id, final_test=True
    )
    print(
        json.dumps(
            {"campaign_id": result.campaign_id, "selected_model_id": result.selected_model_id}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
