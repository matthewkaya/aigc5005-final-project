"""Evaluation, validation-only selection, and one-time final-test reporting."""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import tempfile
import time
import uuid
from collections.abc import Callable, Collection, Sequence
from contextlib import contextmanager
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
    confusion_actual_labels: tuple[str, ...] = ()
    confusion_prediction_labels: tuple[str, ...] = ()
    out_of_coverage_prediction_count: int = 0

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
    campaign_id: str | None = None
    dataset_fingerprint: str | None = None
    configuration_fingerprint: str | None = None
    evidence_sha256: str | None = None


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
    permitted_prediction_labels: Sequence[str] | None = None,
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
    prediction_classes = tuple(permitted_prediction_labels or classes)
    if (
        not prediction_classes
        or len(set(prediction_classes)) != len(prediction_classes)
        or not expected.issubset(prediction_classes)
    ):
        raise EvaluationError("permitted prediction labels must include all evaluation classes")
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
        if prediction.label not in prediction_classes:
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
    full_confusion = confusion_matrix(truths, predictions, labels=list(prediction_classes))
    actual_indices = [prediction_classes.index(label) for label in classes]
    confusion = full_confusion[actual_indices, :].tolist()
    return EvaluationSummary(
        split=DataSplit(split.name),
        metrics=metrics,
        per_class=per_class,
        confusion=confusion,
        latency=latency,
        sample_count=len(truths),
        incorrect_count=sum(
            actual != predicted for actual, predicted in zip(truths, predictions, strict=True)
        ),
        errors=tuple(errors),
        confusion_actual_labels=tuple(classes),
        confusion_prediction_labels=prediction_classes,
        out_of_coverage_prediction_count=sum(
            prediction not in expected for prediction in predictions
        ),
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


@dataclass(frozen=True, slots=True)
class HeldOutEvaluationIdentity:
    """Identity for the configured held-out sample, computable before test acquisition."""

    identity_sha256: str
    policy: dict[str, Any]


SEVEN_CATEGORY_PROTOCOL_ID = "revised_seven_category_english_test_v1"


def revised_seven_category_evaluation_identity(config: Any) -> HeldOutEvaluationIdentity:
    """Hash the approved seven-category scope separately from the original eight-class gate."""

    from agentsfer.data import REVISED_SEVEN_CATEGORY_LABELS

    original = heldout_evaluation_identity(config)
    policy = {
        **original.policy,
        "protocol_id": SEVEN_CATEGORY_PROTOCOL_ID,
        "categories": list(REVISED_SEVEN_CATEGORY_LABELS),
        "omitted_categories": ["work_order"],
        "coverage": "7_of_8",
        "sample_count": 700,
        "full_eight_category_evaluation": False,
    }
    digest = hashlib.sha256(
        json.dumps(policy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return HeldOutEvaluationIdentity(digest, policy)


def heldout_evaluation_identity(config: Any) -> HeldOutEvaluationIdentity:
    """Hash the pinned test selection policy without reading held-out records."""

    from agentsfer.data import (
        DATASET_ID,
        DATASET_REVISION,
        DEFAULT_SAMPLING_SEED,
        DOCUMENT_LABELS,
        SAMPLING_POLICY_VERSION,
        TEST_QUOTA,
    )

    settings = config.dataset
    quota = settings.target_rows_per_category[DataSplit.TEST]
    if (
        settings.repository != DATASET_ID
        or settings.revision != DATASET_REVISION
        or tuple(sorted(settings.categories)) != tuple(sorted(DOCUMENT_LABELS))
        or settings.text_column != "file_content"
        or settings.label_column != "document_type"
        or settings.split_column != "split"
        or settings.issuer_column != "company"
        or settings.language_column != "locale"
        or settings.language_value != "en"
        or config.project.random_seed != DEFAULT_SAMPLING_SEED
        or quota != TEST_QUOTA
        or not settings.preserve_official_issuer_splits
    ):
        raise EvaluationError("Held-out identity differs from the pinned sampling policy")
    policy = {
        "dataset_repository": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "official_partition": DataSplit.TEST.value,
        "categories": sorted(settings.categories),
        "text_column": settings.text_column,
        "label_column": settings.label_column,
        "split_column": settings.split_column,
        "issuer_column": settings.issuer_column,
        "language_column": settings.language_column,
        "language_value": settings.language_value,
        "sampling_seed": config.project.random_seed,
        "sampling_policy_version": SAMPLING_POLICY_VERSION,
        "quota_per_category": quota,
        "preserve_official_issuer_splits": settings.preserve_official_issuer_splits,
    }
    digest = hashlib.sha256(
        json.dumps(policy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return HeldOutEvaluationIdentity(digest, policy)


def _test_manifest_fingerprint(split: DatasetSplit, identity: HeldOutEvaluationIdentity) -> str:
    manifest = {
        "identity_sha256": identity.identity_sha256,
        "records": [
            {
                "document_id_sha256": hashlib.sha256(record.doc_id.encode("utf-8")).hexdigest(),
                "issuer_sha256": hashlib.sha256(
                    record.company.casefold().encode("utf-8")
                ).hexdigest(),
                "label": record.document_type,
                "text_sha256": hashlib.sha256(record.file_content.encode("utf-8")).hexdigest(),
            }
            for record in sorted(split.records, key=lambda row: row.doc_id)
        ],
    }
    return hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _gate_seal(record: dict[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in record.items() if key != "record_sha256"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {**body, "record_sha256": hashlib.sha256(encoded).hexdigest()}


def _write_gate(path: Path, record: dict[str, Any]) -> None:
    encoded = json.dumps(_gate_seal(record), indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_gate(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError("Held-out evaluation ledger is missing or corrupted") from exc
    if not isinstance(record, dict):
        raise EvaluationError("Held-out evaluation ledger schema is invalid")
    recorded = record.get("record_sha256")
    body = {key: value for key, value in record.items() if key != "record_sha256"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if not isinstance(recorded, str) or hashlib.sha256(encoded).hexdigest() != recorded:
        raise EvaluationError("Held-out evaluation ledger checksum is invalid")
    return record


@contextmanager
def _evaluation_lock(path: Path):
    lock_path = path.with_suffix(".lock")
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise EvaluationError(
            "Held-out evaluation is already active or has an interrupted lock; fail closed"
        ) from exc
    try:
        yield
    finally:
        os.close(descriptor)
        lock_path.unlink(missing_ok=True)


class FinalEvaluationCampaign:
    """Single-use local gate keyed by held-out data policy, not campaign or model IDs."""

    def __init__(
        self,
        campaign_id: str,
        reports_dir: str | Path,
        identity: HeldOutEvaluationIdentity,
    ) -> None:
        if not campaign_id or any(
            char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for char in campaign_id
        ):
            raise EvaluationError(
                "campaign_id must contain only letters, digits, hyphens, or underscores"
            )
        self.campaign_id = campaign_id
        self.reports_dir = Path(reports_dir)
        self.identity = identity
        self.ledger_dir = self.reports_dir / "final_evaluations"
        self.ledger_path = self.ledger_dir / f"{identity.identity_sha256}.json"

    def evaluate_final(
        self,
        *,
        campaign_store: Any,
        config: Any,
        tracker: Any,
        registry: VersionedModelRegistry,
        cards: Any,
        dataset_fingerprint: str,
        adapters: dict[str, Any],
        test_loader: Callable[[], DatasetSplit],
        classes: Sequence[str],
        permitted_prediction_labels: Sequence[str] | None = None,
        warmup_runs: int = 20,
        excluded_issuers: Collection[str] = (),
        excluded_document_ids: Collection[str] = (),
    ) -> EvaluationSummary:
        """Verify selection and artifact first; persist authorization before lazy test access."""

        if self.identity.policy.get("protocol_id") == SEVEN_CATEGORY_PROTOCOL_ID:
            configured_identity = revised_seven_category_evaluation_identity(config)
        else:
            configured_identity = heldout_evaluation_identity(config)
        if configured_identity != self.identity:
            raise EvaluationError(
                "Held-out evaluation identity does not match the pinned configured sampling policy"
            )
        try:
            selection = campaign_store.load_completed(
                self.campaign_id,
                config=config,
                tracker=tracker,
                registry=registry,
                cards=cards,
                dataset_fingerprint=dataset_fingerprint,
            )
        except Exception as exc:
            if isinstance(exc, EvaluationError):
                raise
            raise EvaluationError(f"Validation campaign evidence was rejected: {exc}") from exc
        if not selection.registry_version or not selection.run_id:
            raise EvaluationError("Validated selection has no frozen registry version or run ID")
        adapter = adapters.get(selection.model_id)
        if adapter is None or not callable(getattr(adapter, "deserialize_model", None)):
            raise EvaluationError("Selected model adapter is unavailable")

        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        access_started = False
        with _evaluation_lock(self.ledger_path):
            state: dict[str, Any] | None = None
            attempt: dict[str, Any] | None = None
            try:
                if self.ledger_path.exists():
                    state = _read_gate(self.ledger_path)
                    if state.get("identity") != self.identity.policy:
                        raise EvaluationError(
                            "Held-out identity does not match the existing ledger"
                        )
                    if state.get("status") not in {"FAILED_PRE_ACCESS", "AUTHORIZED"}:
                        raise EvaluationError(
                            "Held-out evaluation was already started; a new ID cannot "
                            "bypass the gate"
                        )
                else:
                    state = {
                        "schema_version": 1,
                        "identity": self.identity.policy,
                        "identity_sha256": self.identity.identity_sha256,
                        "attempts": [],
                    }
                attempt = {
                    "attempt_id": uuid.uuid4().hex,
                    "campaign_id": self.campaign_id,
                    "selected_model_id": selection.model_id,
                    "selected_registry_version": selection.registry_version,
                    "selected_run_id": selection.run_id,
                    "validation_campaign_sha256": selection.evidence_sha256,
                    "status": "AUTHORIZED",
                    "stage": "authorized_before_test_access",
                    "test_access_started": False,
                    "authorized_at_utc": datetime.now(UTC).isoformat(),
                    "failure_type": None,
                }
                state["attempts"].append(attempt)
                state["status"] = "AUTHORIZED"
                _write_gate(self.ledger_path, state)

                model_load_started = time.perf_counter()
                metadata = registry.metadata(selection.registry_version)
                try:
                    if metadata.get("artifact_type") == "huggingface_external":
                        resolver = getattr(adapter, "resolve_external_artifact", None)
                        if not callable(resolver):
                            raise EvaluationError(
                                "Selected external model has no pinned artifact resolver"
                            )
                        model = registry.load_external_verified(
                            selection.registry_version, resolver, adapter.deserialize_model
                        )
                    else:
                        model = registry.load_verified(
                            selection.registry_version, adapter.deserialize_model
                        )
                except RegistryError as exc:
                    raise EvaluationError(
                        "Cannot integrity-load selected model version "
                        f"{selection.registry_version}: {exc}"
                    ) from exc
                except Exception as exc:
                    raise EvaluationError(
                        f"Selected artifact could not be deserialized: {type(exc).__name__}"
                    ) from exc
                if model.model_id != selection.model_id:
                    raise EvaluationError(
                        "Verified artifact does not match frozen validation selection"
                    )
                model_load_duration_seconds = time.perf_counter() - model_load_started

                attempt["status"] = "IN_PROGRESS"
                attempt["stage"] = "test_acquisition_started"
                attempt["test_access_started"] = True
                attempt["test_access_started_at_utc"] = datetime.now(UTC).isoformat()
                state["status"] = "IN_PROGRESS"
                _write_gate(self.ledger_path, state)
                access_started = True

                test_split = test_loader()
                attempt["test_manifest_sha256"] = _test_manifest_fingerprint(
                    test_split, self.identity
                )
                attempt["test_subset_count"] = len(test_split.records)
                attempt["stage"] = "test_subset_acquired"
                _write_gate(self.ledger_path, state)
                if test_split.name is not DataSplit.TEST:
                    raise EvaluationError("Final evaluation provider must return the test split")
                quota = self.identity.policy["quota_per_category"]
                expected_categories = set(self.identity.policy["categories"])
                if len(test_split.records) != quota * len(expected_categories):
                    raise EvaluationError(
                        "Held-out subset count does not match its pinned identity"
                    )
                counts = {label: 0 for label in expected_categories}
                for record in test_split.records:
                    if record.locale != self.identity.policy["language_value"]:
                        raise EvaluationError("Held-out subset contains an unsupported language")
                    if record.document_type not in counts:
                        raise EvaluationError("Held-out subset contains an unsupported category")
                    counts[record.document_type] += 1
                if any(count != quota for count in counts.values()):
                    raise EvaluationError("Held-out category quotas do not match pinned identity")
                known_issuers = {issuer.strip().casefold() for issuer in excluded_issuers}
                test_issuers = {record.company.strip().casefold() for record in test_split.records}
                if known_issuers & test_issuers:
                    raise EvaluationError(
                        "Issuer overlap detected between development and test splits"
                    )
                if {record.doc_id for record in test_split.records} & set(excluded_document_ids):
                    raise EvaluationError(
                        "Document ID overlap detected between development and test splits"
                    )
                summary = evaluate_model(
                    model,
                    test_split,
                    classes,
                    warmup_runs=warmup_runs,
                    measure_latency=True,
                    permitted_prediction_labels=permitted_prediction_labels,
                )
                configured_categories = set(config.dataset.categories)
                covered_categories = set(self.identity.policy["categories"])
                evaluation_scope = {
                    "protocol_id": self.identity.policy.get(
                        "protocol_id", "pinned_full_eight_category_v1"
                    ),
                    "covered_categories": sorted(covered_categories),
                    "covered_category_count": len(covered_categories),
                    "configured_category_count": len(configured_categories),
                    "unverified_categories": sorted(configured_categories - covered_categories),
                    "sample_count": len(test_split.records),
                    "full_eight_category_evaluation": covered_categories == configured_categories,
                }
                completed = {
                    "campaign_id": self.campaign_id,
                    "heldout_identity_sha256": self.identity.identity_sha256,
                    "validation_campaign_path": f"campaigns/{self.campaign_id}.json",
                    "validation_campaign_sha256": selection.evidence_sha256,
                    "dataset_fingerprint": selection.dataset_fingerprint,
                    "configuration_fingerprint": selection.configuration_fingerprint,
                    "frozen_selection": {
                        "model_id": selection.model_id,
                        "registry_version": selection.registry_version,
                        "run_id": selection.run_id,
                        "campaign_id": selection.campaign_id,
                        "evidence_sha256": selection.evidence_sha256,
                    },
                    "selected_model_id": selection.model_id,
                    "selected_registry_version": selection.registry_version,
                    "selected_run_id": selection.run_id,
                    "validation_macro_f1_means": selection.validation_means,
                    "validation_aggregates": selection.validation_aggregates,
                    "validation_results": selection.validation_results,
                    "effective_tie_delta": selection.tie_delta,
                    "evaluation_scope": evaluation_scope,
                    "status": "completed",
                    "started_at_utc": attempt["authorized_at_utc"],
                    "completed_at_utc": datetime.now(UTC).isoformat(),
                    "model_load_duration_seconds": model_load_duration_seconds,
                    "test_manifest_sha256": attempt["test_manifest_sha256"],
                    "evaluation": summary.to_dict(),
                }
                attempt["final_report"] = completed
                attempt.update({key: value for key, value in completed.items() if key != "status"})
                attempt["status"] = "COMPLETED"
                attempt["stage"] = "completed"
                state["status"] = "COMPLETED"
                _write_gate(self.ledger_path, state)
                _update_final_report(self.reports_dir / "final.json", self.campaign_id, completed)
                return summary
            except Exception as exc:
                if state is not None and attempt is not None and state.get("status") != "COMPLETED":
                    attempt["status"] = (
                        "FAILED_AFTER_ACCESS" if access_started else "FAILED_PRE_ACCESS"
                    )
                    attempt["failure_stage"] = attempt.get("stage")
                    attempt["stage"] = (
                        "failure_after_test_access"
                        if access_started
                        else "failure_before_test_access"
                    )
                    attempt["failure_type"] = type(exc).__name__
                    attempt["failed_at_utc"] = datetime.now(UTC).isoformat()
                    state["status"] = attempt["status"]
                    try:
                        _write_gate(self.ledger_path, state)
                    except OSError:
                        pass
                raise


def recover_completed_final_report(reports_dir: str | Path, config: Any) -> dict[str, Any]:
    """Rebuild a missing final.json entry from completed ledger evidence without reevaluation."""

    identity = heldout_evaluation_identity(config)
    ledger = Path(reports_dir) / "final_evaluations" / f"{identity.identity_sha256}.json"
    state = _read_gate(ledger)
    if state.get("status") != "COMPLETED" or state.get("identity") != identity.policy:
        raise EvaluationError("No completed held-out evaluation is available for report recovery")
    attempts = state.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise EvaluationError("Completed evaluation ledger has no attempt history")
    completed_attempt = attempts[-1]
    report = completed_attempt.get("final_report")
    if (
        completed_attempt.get("status") != "COMPLETED"
        or not isinstance(report, dict)
        or report.get("heldout_identity_sha256") != identity.identity_sha256
        or report.get("status") != "completed"
    ):
        raise EvaluationError("Completed evaluation report evidence is invalid")
    campaign_id = report.get("campaign_id")
    if not isinstance(campaign_id, str) or not campaign_id:
        raise EvaluationError("Completed evaluation report has no campaign ID")
    _update_final_report(Path(reports_dir) / "final.json", campaign_id, report)
    return report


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
    if not isinstance(campaign_id, str) or result.get("campaign_id") != campaign_id:
        raise EvaluationError("Final report campaign identity is invalid")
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
        current = existing["campaigns"].get(campaign_id)
        if current is not None:
            if current != result:
                raise EvaluationError("Refusing to overwrite completed final evaluation evidence")
            return
        existing["campaigns"][campaign_id] = result
        _atomic_json(path, existing)
    finally:
        lock.unlink(missing_ok=True)
