"""Shared, text-only contracts between the data and model components."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Protocol, runtime_checkable


class DataSplit(StrEnum):
    """The immutable split names used by the source dataset."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


_CLASSIFICATION_METRIC_TOKENS = frozenset(
    {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc",
        "averageprecision",
        "sensitivity",
        "specificity",
    }
)
_NONNEGATIVE_METRIC_TOKENS = frozenset(
    {"loss", "latency", "duration", "elapsed", "time", "seconds", "ms", "milliseconds"}
)


def validate_metric_value(name: str, value: int | float) -> float:
    """Validate a numeric metric using the project's documented name semantics.

    Classification scores (accuracy, precision, recall, F1, AUC, sensitivity,
    specificity) use fractions in [0, 1]. Loss, latency, duration, elapsed-time,
    and count/support metrics are non-negative. Other diagnostic scalars must be
    finite but may be signed (for example, a correlation coefficient).
    """

    if not isinstance(name, str) or not name.strip():
        raise ValueError("metric name must be a non-empty string")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"metric {name!r} must be numeric")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"metric {name!r} must be finite") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"metric {name!r} must be finite")
    tokens = set(re.findall(r"[a-z0-9]+", name.casefold()))
    if tokens & _CLASSIFICATION_METRIC_TOKENS:
        if not 0.0 <= numeric <= 1.0:
            raise ValueError(f"classification score {name!r} must be in [0, 1]")
    elif tokens & _NONNEGATIVE_METRIC_TOKENS or tokens & {"count", "support", "samples"}:
        if numeric < 0.0:
            raise ValueError(f"metric {name!r} must be non-negative")
    return numeric


def _require_nonempty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """A model-ready text/label pair without source metadata."""

    text: str
    label: str

    def __post_init__(self) -> None:
        _require_nonempty(self.text, "text")
        _require_nonempty(self.label, "label")


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """A source document with audit metadata kept separate from model input."""

    doc_id: str
    split: DataSplit | str
    document_type: str
    locale: str
    company: str
    source: str
    file_content: str
    variant: str | None = None

    def __post_init__(self) -> None:
        try:
            normalized_split = DataSplit(self.split)
        except ValueError as exc:
            raise ValueError(f"Unsupported split: {self.split!r}") from exc
        object.__setattr__(self, "split", normalized_split)

        for field_name in (
            "doc_id",
            "document_type",
            "locale",
            "company",
            "source",
            "file_content",
        ):
            _require_nonempty(getattr(self, field_name), field_name)
        if self.variant is not None:
            _require_nonempty(self.variant, "variant")

    @property
    def model_text(self) -> str:
        """Return the only field permitted as a classifier input."""

        return self.file_content

    def to_training_example(self) -> TrainingExample:
        """Convert train/validation data to text and label, never test data."""

        if self.split is DataSplit.TEST:
            raise ValueError("Test records cannot be converted to training examples")
        return TrainingExample(text=self.model_text, label=self.document_type)


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    """Records for one source-defined split."""

    name: DataSplit | str
    records: tuple[DocumentRecord, ...]

    def __post_init__(self) -> None:
        try:
            normalized_name = DataSplit(self.name)
        except ValueError as exc:
            raise ValueError(f"Unsupported split: {self.name!r}") from exc
        object.__setattr__(self, "name", normalized_name)
        normalized_records = tuple(self.records)
        object.__setattr__(self, "records", normalized_records)

        if not normalized_records:
            raise ValueError(f"{normalized_name.value} split must not be empty")

        seen_ids: set[str] = set()
        for record in normalized_records:
            if record.split is not normalized_name:
                raise ValueError(
                    f"Record {record.doc_id!r} belongs to {record.split.value}, "
                    f"not {normalized_name.value}"
                )
            if record.doc_id in seen_ids:
                raise ValueError(
                    f"Duplicate document ID in {normalized_name.value}: {record.doc_id}"
                )
            seen_ids.add(record.doc_id)

    def training_examples(self) -> tuple[TrainingExample, ...]:
        """Return model-ready examples only for train or validation."""

        if self.name is DataSplit.TEST:
            raise ValueError("Test split is reserved for final evaluation")
        return tuple(record.to_training_example() for record in self.records)


@dataclass(frozen=True, slots=True)
class DatasetPartitions:
    """Train, validation, and test partitions preserving issuer-held-out splits."""

    train: DatasetSplit
    validation: DatasetSplit
    test: DatasetSplit

    def __post_init__(self) -> None:
        expected = (
            ("train", DataSplit.TRAIN),
            ("validation", DataSplit.VALIDATION),
            ("test", DataSplit.TEST),
        )
        for field_name, expected_name in expected:
            partition = getattr(self, field_name)
            if partition.name is not expected_name:
                raise ValueError(
                    f"{field_name} partition must be named {expected_name.value}, "
                    f"not {partition.name.value}"
                )

        seen_ids: set[str] = set()
        issuers_by_split: dict[DataSplit, set[str]] = {}
        for partition in (self.train, self.validation, self.test):
            issuers: set[str] = set()
            for record in partition.records:
                if record.doc_id in seen_ids:
                    raise ValueError(f"Document ID occurs in multiple splits: {record.doc_id}")
                seen_ids.add(record.doc_id)
                issuers.add(record.company.strip().casefold())
            issuers_by_split[partition.name] = issuers

        split_items = tuple(issuers_by_split.items())
        for index, (left_name, left_issuers) in enumerate(split_items):
            for right_name, right_issuers in split_items[index + 1 :]:
                overlap = left_issuers & right_issuers
                if overlap:
                    example = sorted(overlap)[0]
                    raise ValueError(
                        f"Issuer overlap between {left_name.value} and {right_name.value}: "
                        f"{example}"
                    )


@dataclass(frozen=True, slots=True)
class Prediction:
    """One predicted label and normalized scores for the available classes."""

    label: str
    scores: Mapping[str, float]

    def __post_init__(self) -> None:
        _require_nonempty(self.label, "label")
        copied_scores = dict(self.scores)
        if not copied_scores:
            raise ValueError("scores must contain at least one class score")
        for class_label, score in copied_scores.items():
            _require_nonempty(class_label, "score label")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError("class scores must be numeric")
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                raise ValueError("class scores must be finite and in [0, 1]")
        if self.label not in copied_scores:
            raise ValueError("predicted label must be present in scores")
        if not math.isclose(sum(copied_scores.values()), 1.0, abs_tol=1e-6, rel_tol=0.0):
            raise ValueError("normalized class scores must sum to 1")
        object.__setattr__(self, "scores", MappingProxyType(copied_scores))

    @property
    def confidence(self) -> float:
        """Return the predicted-label score, which is not calibrated for every model."""

        return self.scores[self.label]


@runtime_checkable
class TextClassifier(Protocol):
    """Training and prediction contract shared by all model implementations."""

    @property
    def model_id(self) -> str: ...

    @property
    def classes(self) -> tuple[str, ...]: ...

    def fit(
        self,
        training: Sequence[TrainingExample],
        validation: Sequence[TrainingExample],
        *,
        seed: int,
    ) -> None: ...

    def predict(self, text: str) -> Prediction: ...


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Per-document latency summary measured for one hardware/runtime setup."""

    p50_ms: float
    p95_ms: float
    sample_count: int
    device: str = "cpu"
    batch_size: int = 1

    def __post_init__(self) -> None:
        _require_nonempty(self.device, "device")
        if not math.isfinite(self.p50_ms) or self.p50_ms < 0:
            raise ValueError("p50_ms must be finite and non-negative")
        if not math.isfinite(self.p95_ms) or self.p95_ms < self.p50_ms:
            raise ValueError("p95_ms must be finite and greater than or equal to p50_ms")
        if self.sample_count <= 0:
            raise ValueError("sample_count must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    """Auditable result record for validation or final-test evaluation."""

    run_id: str
    model_id: str
    data_revision: str
    code_commit: str
    sampling_seed: int
    model_seed: int
    evaluation_split: DataSplit | str
    metrics: Mapping[str, float]
    latency: LatencySummary | None = None

    def __post_init__(self) -> None:
        for field_name in ("run_id", "model_id", "data_revision", "code_commit"):
            _require_nonempty(getattr(self, field_name), field_name)
        try:
            split = DataSplit(self.evaluation_split)
        except ValueError as exc:
            raise ValueError(f"Unsupported evaluation split: {self.evaluation_split!r}") from exc
        if split is DataSplit.TRAIN:
            raise ValueError(
                "Experiments may report validation or final test metrics, not train metrics"
            )
        object.__setattr__(self, "evaluation_split", split)

        copied_metrics = dict(self.metrics)
        if "macro_f1" not in copied_metrics:
            raise ValueError("metrics must include macro_f1")
        for metric_name, value in copied_metrics.items():
            _require_nonempty(metric_name, "metric name")
            validate_metric_value(metric_name, value)
        object.__setattr__(self, "metrics", MappingProxyType(copied_metrics))
