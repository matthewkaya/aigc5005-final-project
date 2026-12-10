"""Evaluation, validation-only selection, and one-time final-test reporting."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import tempfile
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from agentsfer.contracts import DatasetSplit, DataSplit, LatencySummary, TextClassifier
from agentsfer.registry import RegistryError, VersionedModelRegistry


class EvaluationError(ValueError):
    """Raised when an evaluation violates split, selection, or campaign policy."""


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    split: DataSplit
    metrics: dict[str, float]
    per_class: dict[str, dict[str, float | int]]
    confusion: list[list[int]]
    latency: LatencySummary | None
    sample_count: int
    incorrect_count: int
    errors: tuple[dict[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["split"] = self.split.value
        return result


@dataclass(frozen=True, slots=True)
class FrozenSelection:
    """Validation-derived selection capability required before test-data access."""

    model_id: str
    validation_means: dict[str, float]
    validation_aggregates: dict[str, dict[str, dict[str, float]]]
    validation_results: dict[str, list[dict[str, Any]]]
    tie_delta: float
    registry_version: str | None = None
    run_id: str | None = None


def freeze_validation_selection(
    summaries: dict[str, Sequence[EvaluationSummary]], *, tie_delta: float
) -> FrozenSelection:
    """Choose and freeze a model exclusively from validation summaries."""

    selected = select_validation_model(summaries, tie_delta=tie_delta)
    means = {
        model_id: statistics.mean(run.metrics["macro_f1"] for run in runs)
        for model_id, runs in summaries.items()
    }
    aggregates = {model_id: aggregate_metrics(runs) for model_id, runs in summaries.items()}
    validation_results = {
        model_id: [summary.to_dict() for summary in runs] for model_id, runs in summaries.items()
    }
    return FrozenSelection(selected, means, aggregates, validation_results, tie_delta)


def evaluate_model(
    model: TextClassifier,
    split: DatasetSplit,
    classes: Sequence[str],
    *,
    warmup_runs: int = 20,
    measure_latency: bool = True,
    error_limit: int = 100,
) -> EvaluationSummary:
    """Evaluate against one split; error records contain hashes, never source text or IDs."""

    if split.name not in {DataSplit.TRAIN, DataSplit.VALIDATION, DataSplit.TEST}:
        raise EvaluationError("Unsupported evaluation split")
    if not classes or len(set(classes)) != len(classes):
        raise EvaluationError("classes must be a non-empty unique sequence")
    if isinstance(warmup_runs, bool) or not isinstance(warmup_runs, int) or warmup_runs < 0:
        raise EvaluationError("warmup_runs must be a non-negative integer")
    if isinstance(error_limit, bool) or not isinstance(error_limit, int) or error_limit < 10:
        raise EvaluationError("error_limit must be an integer of at least 10")
    expected = set(classes)
    if any(record.document_type not in expected for record in split.records):
        raise EvaluationError("Evaluation split contains labels outside the configured classes")

    first_text = split.records[0].model_text
    for _ in range(warmup_runs if measure_latency else 0):
        model.predict(first_text)
    truths: list[str] = []
    predictions: list[str] = []
    durations_ms: list[float] = []
    errors: list[dict[str, str]] = []
    for record in split.records:
        started = time.perf_counter_ns() if measure_latency else 0
        prediction = model.predict(record.model_text)
        if measure_latency:
            durations_ms.append((time.perf_counter_ns() - started) / 1_000_000)
        if prediction.label not in expected:
            raise EvaluationError(f"Model predicted an unconfigured class: {prediction.label!r}")
        truths.append(record.document_type)
        predictions.append(prediction.label)
        if prediction.label != record.document_type and len(errors) < error_limit:
            digest = hashlib.sha256(record.doc_id.encode("utf-8")).hexdigest()[:16]
            errors.append(
                {
                    "document_id_sha256_prefix": digest,
                    "actual": record.document_type,
                    "predicted": prediction.label,
                }
            )

    precision, recall, f1, supports = precision_recall_fscore_support(
        truths, predictions, labels=list(classes), average=None, zero_division=0
    )
    accuracy = float(accuracy_score(truths, predictions))
    metrics = {
        "macro_f1": float(f1.mean()),
        "accuracy": accuracy,
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
    }
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(supports[index]),
        }
        for index, label in enumerate(classes)
    }
    latency = None
    if measure_latency:
        ordered = sorted(durations_ms)
        p50 = _percentile(ordered, 50)
        p95 = _percentile(ordered, 95)
        latency = LatencySummary(
            p50_ms=p50,
            p95_ms=max(p50, p95),
            sample_count=len(ordered),
            device="cpu",
            batch_size=1,
        )
        metrics["latency_per_document_ms"] = latency.p95_ms
    return EvaluationSummary(
        split=DataSplit(split.name),
        metrics=metrics,
        per_class=per_class,
        confusion=confusion_matrix(truths, predictions, labels=list(classes)).tolist(),
        latency=latency,
        sample_count=len(truths),
        incorrect_count=sum(
            actual != predicted for actual, predicted in zip(truths, predictions, strict=True)
        ),
        errors=tuple(errors),
    )


def _percentile(ordered: list[float], percentile: int) -> float:
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * percentile / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def aggregate_metrics(runs: Sequence[EvaluationSummary]) -> dict[str, dict[str, float]]:
    """Return per-metric mean and sample standard deviation across independent runs."""

    if not runs:
        raise EvaluationError("At least one run is required for aggregation")
    names = set(runs[0].metrics)
    if any(set(run.metrics) != names for run in runs):
        raise EvaluationError("All runs must report the same metric names")
    return {
        name: {
            "mean": statistics.mean(run.metrics[name] for run in runs),
            "std": statistics.stdev(run.metrics[name] for run in runs) if len(runs) > 1 else 0.0,
        }
        for name in sorted(names)
    }


def select_validation_model(
    summaries: dict[str, Sequence[EvaluationSummary]], *, tie_delta: float
) -> str:
    """Select by mean validation Macro F1; effective ties favor lower p95 latency, then name."""

    if not summaries or tie_delta < 0:
        raise EvaluationError("Validation summaries and a non-negative tie delta are required")
    means = {
        model_id: statistics.mean(run.metrics["macro_f1"] for run in runs)
        for model_id, runs in summaries.items()
        if runs and all(run.split is DataSplit.VALIDATION for run in runs)
    }
    if len(means) != len(summaries):
        raise EvaluationError("Model selection accepts validation results only")
    maximum = max(means.values())
    tied = [model_id for model_id, score in means.items() if maximum - score <= tie_delta]

    def latency(model_id: str) -> float:
        values = [run.latency.p95_ms for run in summaries[model_id] if run.latency is not None]
        return statistics.mean(values) if values else float("inf")

    return min(tied, key=lambda model_id: (latency(model_id), model_id))


class FinalEvaluationCampaign:
    """Persist a one-attempt final-test gate per campaign; independent IDs are separate runs."""

    def __init__(self, campaign_id: str, reports_dir: str | Path = "reports") -> None:
        if not campaign_id or any(
            char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for char in campaign_id
        ):
            raise EvaluationError(
                "campaign_id must contain only letters, digits, hyphens, or underscores"
            )
        self.campaign_id = campaign_id
        self.reports_dir = Path(reports_dir)
        self.ledger_dir = self.reports_dir / "final_evaluations"

    def evaluate_final(
        self,
        *,
        selection: FrozenSelection,
        registry: VersionedModelRegistry,
        deserializer: Callable[[Path], TextClassifier],
        external_resolver: Callable[[str, str, tuple[str, ...]], str | Path] | None = None,
        test_loader: Callable[[], DatasetSplit],
        classes: Sequence[str],
        warmup_runs: int = 20,
        excluded_issuers: Collection[str] = (),
        excluded_document_ids: Collection[str] = (),
    ) -> EvaluationSummary:
        """Access the lazy test provider once, only after a validation selection is supplied."""

        if not isinstance(selection, FrozenSelection) or not selection.model_id:
            raise EvaluationError("Freeze validation model selection before final test access")
        if not selection.registry_version:
            raise EvaluationError("Selection does not contain a frozen registry version")
        if not selection.run_id:
            raise EvaluationError(
                "Selection does not identify the validation-selected experiment run"
            )
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        marker = self.ledger_dir / f"{self.campaign_id}.json"
        try:
            descriptor = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError as exc:
            raise EvaluationError(
                f"Final test has already been attempted for campaign {self.campaign_id}"
            ) from exc
        started_record = {
            "campaign_id": self.campaign_id,
            "selected_model_id": selection.model_id,
            "selected_registry_version": selection.registry_version,
            "selected_run_id": selection.run_id,
            "validation_macro_f1_means": selection.validation_means,
            "validation_aggregates": selection.validation_aggregates,
            "validation_results": selection.validation_results,
            "effective_tie_delta": selection.tie_delta,
            "status": "started",
            "started_at_utc": datetime.now(UTC).isoformat(),
        }
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(started_record, stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            load_started = time.perf_counter()
            try:
                metadata = registry.metadata(selection.registry_version)
                if (
                    metadata.get("model_name") != selection.model_id
                    or metadata.get("experiment_id") != selection.run_id
                    or metadata.get("version") != selection.registry_version
                ):
                    raise EvaluationError(
                        "Registry version does not match the frozen validation model and run"
                    )
                if metadata.get("artifact_type") == "huggingface_external":
                    if external_resolver is None:
                        raise EvaluationError(
                            "External model evaluation requires its pinned-revision resolver"
                        )
                    model = registry.load_external_verified(
                        selection.registry_version, external_resolver, deserializer
                    )
                else:
                    model = registry.load_verified(selection.registry_version, deserializer)
            except RegistryError as exc:
                raise EvaluationError(
                    "Cannot integrity-load selected model version "
                    f"{selection.registry_version}: {exc}"
                ) from exc
            if model.model_id != selection.model_id:
                raise EvaluationError(
                    "Verified artifact does not match the frozen validation selection"
                )
            model_load_duration_seconds = time.perf_counter() - load_started
            test_split = test_loader()
            if test_split.name is not DataSplit.TEST:
                raise EvaluationError("Final evaluation provider must return the test split")
            known_issuers = {issuer.strip().casefold() for issuer in excluded_issuers}
            test_issuers = {record.company.strip().casefold() for record in test_split.records}
            if known_issuers & test_issuers:
                raise EvaluationError("Issuer overlap detected between development and test splits")
            if {record.doc_id for record in test_split.records} & set(excluded_document_ids):
                raise EvaluationError(
                    "Document ID overlap detected between development and test splits"
                )
            summary = evaluate_model(
                model, test_split, classes, warmup_runs=warmup_runs, measure_latency=True
            )
            completed = {
                **started_record,
                "status": "completed",
                "completed_at_utc": datetime.now(UTC).isoformat(),
                "model_load_duration_seconds": model_load_duration_seconds,
                "evaluation": summary.to_dict(),
            }
            _atomic_json(marker, completed)
            _update_final_report(self.reports_dir / "final.json", self.campaign_id, completed)
            return summary
        except Exception as exc:
            failed = {**started_record, "status": "failed", "failure_type": type(exc).__name__}
            _atomic_json(marker, failed)
            raise


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _update_final_report(path: Path, campaign_id: str, result: dict[str, Any]) -> None:
    lock = path.with_suffix(".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise EvaluationError("Another final report update is in progress") from exc
    os.close(descriptor)
    try:
        existing = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"campaigns": {}}
        )
        if not isinstance(existing, dict) or not isinstance(existing.get("campaigns"), dict):
            raise EvaluationError("reports/final.json has an invalid schema")
        existing["campaigns"][campaign_id] = result
        _atomic_json(path, existing)
    finally:
        lock.unlink(missing_ok=True)
