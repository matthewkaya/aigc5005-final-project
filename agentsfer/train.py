"""Reproducible training orchestration for injected baseline/classical/HF adapters."""

from __future__ import annotations

import argparse
import importlib
import json
import random
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agentsfer.campaign import CampaignError, ValidationCampaignStore
from agentsfer.card import ModelCardGenerator
from agentsfer.config import AppConfig, load_config
from agentsfer.contracts import DatasetSplit, DataSplit, TextClassifier
from agentsfer.evaluate import (
    EvaluationSummary,
    FinalEvaluationCampaign,
    FrozenSelection,
    evaluate_model,
    heldout_evaluation_identity,
    recover_completed_final_report,
    revised_seven_category_evaluation_identity,
)
from agentsfer.registry import VersionedModelRegistry
from agentsfer.tracking import (
    ExperimentTracker,
    TrackingError,
    configuration_fingerprint,
)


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

        reports_dir = self.tracker.results_path.parent
        campaign_store = ValidationCampaignStore(reports_dir)
        campaign_store.begin(
            campaign_id,
            candidates=tuple(self.config.models.candidates),
            seeds=selected_seeds,
            dataset_fingerprint=data.dataset_fingerprint,
            configuration_fingerprint_value=configuration_fingerprint(self.config),
            tie_delta=self.config.evaluation.effective_tie_delta,
        )
        trained: list[TrainedRun] = []
        card_failures: list[BaseException] = []
        try:
            classes = self.config.dataset.categories
            training_examples = data.train.training_examples()
            validation_examples = data.validation.training_examples()
            for model_id in self.config.models.candidates:
                adapter = adapters[model_id]
                if adapter.model_id != model_id:
                    raise TrainingIntegrationError(f"Adapter model_id mismatch for {model_id}")
                if adapter.artifact_type not in {
                    "classical",
                    "huggingface",
                    "huggingface_external",
                }:
                    raise TrainingIntegrationError(
                        f"Unsupported artifact_type from adapter {model_id}"
                    )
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
                        campaign_id=campaign_id,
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
                                        "External Hugging Face adapters must return "
                                        "ExternalHubArtifact"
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
                    except Exception as exc:
                        try:
                            self.tracker.fail_run(handle, exc)
                        except TrackingError:
                            pass
                        raise

                    run_record = self.tracker.get_run_record(handle.run_id)
                    campaign_store.record_registered_run(campaign_id, run_record, self.registry)
                    try:
                        card_path = self.cards.generate(version)
                        card_content = card_path.read_text(encoding="utf-8")
                        campaign_store.mark_card_complete(
                            campaign_id,
                            handle.run_id,
                            card_path,
                            card_content,
                            card_root=self.cards.output_dir,
                        )
                        trained.append(
                            TrainedRun(
                                model_id=model_id,
                                seed=seed,
                                run_id=handle.run_id,
                                model_version=version,
                                card_path=card_path,
                                training=training_result,
                                validation=validation_result,
                                training_duration_seconds=fit_seconds,
                            )
                        )
                    except Exception as exc:
                        campaign_store.mark_card_failed(campaign_id, handle.run_id, exc)
                        card_failures.append(exc)
        except Exception as exc:
            try:
                campaign_store.mark_training_failed(campaign_id, exc)
            except CampaignError:
                pass
            raise

        if card_failures:
            campaign_store.require_card_recovery(campaign_id, card_failures[0])
            failure_types = ", ".join(type(error).__name__ for error in card_failures)
            raise TrainingIntegrationError(
                "Validation campaign requires model card recovery before selection; "
                f"failure types: {failure_types}"
            )

        selection = campaign_store.complete(
            campaign_id,
            config=self.config,
            tracker=self.tracker,
            registry=self.registry,
            cards=self.cards,
            dataset_fingerprint=data.dataset_fingerprint,
        )
        final_result = None
        if final_test:
            final_result = _evaluate_campaign(
                campaign_id=campaign_id,
                config=self.config,
                data=data,
                adapters=adapters,
                tracker=self.tracker,
                registry=self.registry,
                cards=self.cards,
                reports_dir=reports_dir,
            )
        return TrainingCampaignResult(
            campaign_id=campaign_id,
            runs=tuple(trained),
            aggregates=selection.validation_aggregates,
            selection=selection,
            final_evaluation=final_result,
        )


def _evaluate_campaign(
    *,
    campaign_id: str,
    config: AppConfig,
    data: TrainingData,
    adapters: Mapping[str, TrainingAdapter],
    tracker: ExperimentTracker,
    registry: VersionedModelRegistry,
    cards: ModelCardGenerator,
    reports_dir: Path,
    identity=None,
    test_loader=None,
    classes: Sequence[str] | None = None,
    permitted_prediction_labels: Sequence[str] | None = None,
) -> EvaluationSummary:
    evaluation_classes = tuple(classes or config.dataset.categories)
    return FinalEvaluationCampaign(
        campaign_id,
        reports_dir,
        identity or heldout_evaluation_identity(config),
    ).evaluate_final(
        campaign_store=ValidationCampaignStore(reports_dir),
        config=config,
        tracker=tracker,
        registry=registry,
        cards=cards,
        dataset_fingerprint=data.dataset_fingerprint,
        adapters=dict(adapters),
        test_loader=test_loader or data.load_test,
        classes=evaluation_classes,
        permitted_prediction_labels=permitted_prediction_labels,
        warmup_runs=config.evaluation.warmup_runs,
        excluded_issuers=data.development_issuers,
        excluded_document_ids=data.development_document_ids,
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
    if isinstance(data, TrainingData):
        return data
    # ``python -m agentsfer.train`` loads this module once as ``__main__`` and
    # a data adapter importing ``agentsfer.train.TrainingData`` can therefore
    # construct an equivalent class from a second module instance. Normalize
    # that API-compatible result through this module's validated contract.
    try:
        return TrainingData(
            train=data.train,
            validation=data.validation,
            load_test=data.load_test,
            dataset_fingerprint=data.dataset_fingerprint,
        )
    except (AttributeError, TypeError, TrainingIntegrationError) as exc:
        raise TrainingIntegrationError("agentsfer.data loader must return TrainingData") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and compare Agentsfer document classifiers")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--campaign-id", default="development-01")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validation-only", action="store_true")
    modes.add_argument("--final-evaluation", action="store_true")
    modes.add_argument("--end-to-end", action="store_true")
    modes.add_argument("--revised-seven-category-evaluation", action="store_true")
    modes.add_argument("--recover-cards", action="store_true")
    modes.add_argument("--recover-final-report", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    tracker = ExperimentTracker(config)
    reports_dir = tracker.results_path.parent
    if args.recover_final_report:
        report = recover_completed_final_report(reports_dir, config)
        print(
            json.dumps(
                {
                    "campaign_id": report["campaign_id"],
                    "status": "report_recovered_without_reevaluation",
                    "heldout_identity_sha256": report["heldout_identity_sha256"],
                },
                sort_keys=True,
            )
        )
        return 0
    registry = VersionedModelRegistry(config)
    cards = ModelCardGenerator(config, registry, tracker)
    if args.recover_cards:
        selection = ValidationCampaignStore(reports_dir).recover_cards(
            args.campaign_id,
            config=config,
            tracker=tracker,
            registry=registry,
            cards=cards,
        )
        output = {
            "campaign_id": args.campaign_id,
            "status": "completed",
            "selected_model_id": selection.model_id,
            "registry_version": selection.registry_version,
            "run_id": selection.run_id,
        }
    elif args.final_evaluation:
        data = _load_training_data(config)
        adapters = load_default_adapters(config)
        summary = _evaluate_campaign(
            campaign_id=args.campaign_id,
            config=config,
            data=data,
            adapters=adapters,
            tracker=tracker,
            registry=registry,
            cards=cards,
            reports_dir=reports_dir,
        )
        output = {"campaign_id": args.campaign_id, "final_evaluation": summary.to_dict()}
    elif args.revised_seven_category_evaluation:
        from agentsfer.data import REVISED_SEVEN_CATEGORY_LABELS, build_revised_seven_category_test

        data = _load_training_data(config)
        adapters = load_default_adapters(config)
        summary = _evaluate_campaign(
            campaign_id=args.campaign_id,
            config=config,
            data=data,
            adapters=adapters,
            tracker=tracker,
            registry=registry,
            cards=cards,
            reports_dir=reports_dir,
            identity=revised_seven_category_evaluation_identity(config),
            test_loader=lambda: build_revised_seven_category_test(
                config, data, config.project.random_seed
            ),
            classes=REVISED_SEVEN_CATEGORY_LABELS,
            permitted_prediction_labels=config.dataset.categories,
        )
        output = {
            "campaign_id": args.campaign_id,
            "protocol_id": "revised_seven_category_english_test_v1",
            "category_coverage": "7_of_8",
            "sample_count": summary.sample_count,
            "full_eight_category_evaluation": False,
            "final_evaluation": summary.to_dict(),
        }
    else:
        data = _load_training_data(config)
        adapters = load_default_adapters(config)
        result = TrainingOrchestrator(config, tracker, registry, cards).run(
            data,
            adapters,
            campaign_id=args.campaign_id,
            final_test=args.end_to_end,
        )
        output = {
            "campaign_id": result.campaign_id,
            "status": "completed",
            "selected_model_id": result.selected_model_id,
            "registry_version": result.selection.registry_version,
            "run_id": result.selection.run_id,
            "final_evaluation": (
                result.final_evaluation.to_dict() if result.final_evaluation is not None else None
            ),
        }
    print(json.dumps(output, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
