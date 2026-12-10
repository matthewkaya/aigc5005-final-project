"""Persistence, repeatability, and privacy tests for experiment tracking."""

from __future__ import annotations

import csv
import json
import uuid
from pathlib import Path

import pytest
from agentsfer.config import load_config
from agentsfer.tracking import ExperimentTracker, TrackingError


@pytest.fixture
def tracker(tmp_path: Path) -> ExperimentTracker:
    return ExperimentTracker(
        load_config(env={}),
        records_dir=tmp_path / "runs",
        results_path=tmp_path / "reports" / "results.csv",
    )


def _start(tracker: ExperimentTracker, seed: int = 42):
    return tracker.start_run(
        model_name="tfidf_logistic_regression",
        hyperparameters={"C": 1.0, "ngram_range": [1, 2]},
        random_seed=seed,
        dataset_fingerprint="sha256:0123456789abcdef",
        library_versions={"scikit-learn": "1.10.0"},
    )


def test_successful_run_persists_record_and_csv(tracker: ExperimentTracker) -> None:
    handle = _start(tracker)
    tracker.complete_run(
        handle,
        training_metrics={"macro_f1": 0.91},
        validation_metrics={"macro_f1": 0.86, "accuracy": 0.87},
        training_duration_seconds=12.5,
    )

    record = json.loads((tracker.records_dir / f"{handle.run_id}.json").read_text())
    assert record["status"] == "succeeded"
    assert record["started_at_utc"].endswith("Z")
    assert record["ended_at_utc"].endswith("Z")
    assert record["dataset_revision"] == load_config(env={}).dataset.revision
    assert len(record["configuration_fingerprint"]) == 64
    assert record["training_duration_seconds"] == 12.5
    assert record["validation_metrics"]["macro_f1"] == 0.86
    assert record["library_versions"]["scikit-learn"] == "1.10.0"
    with tracker.results_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["run_id"] == handle.run_id
    assert rows[0]["status"] == "succeeded"


def test_failed_run_records_status_without_exception_message(tracker: ExperimentTracker) -> None:
    handle = _start(tracker)
    tracker.fail_run(handle, RuntimeError("sensitive user supplied document text"))

    content = (tracker.records_dir / f"{handle.run_id}.json").read_text(encoding="utf-8")
    record = json.loads(content)
    assert record["status"] == "failed"
    assert record["failure_type"] == "RuntimeError"
    assert "sensitive user supplied document text" not in content
    with tracker.results_path.open(encoding="utf-8", newline="") as stream:
        assert next(csv.DictReader(stream))["status"] == "failed"


def test_captures_installed_library_versions_by_default(tracker: ExperimentTracker) -> None:
    handle = tracker.start_run(
        model_name="majority_class",
        hyperparameters={},
        random_seed=42,
        dataset_fingerprint="sha256:0123456789abcdef",
    )
    record = json.loads((tracker.records_dir / f"{handle.run_id}.json").read_text())
    assert record["library_versions"]["python"]


def test_repeated_seeds_create_distinct_experiments(tracker: ExperimentTracker) -> None:
    handles = [_start(tracker, seed) for seed in (17, 42, 73)]
    assert len({handle.run_id for handle in handles}) == 3
    for handle in handles:
        tracker.complete_run(
            handle,
            training_metrics={"macro_f1": 0.9},
            validation_metrics={"macro_f1": 0.85},
            training_duration_seconds=2.0,
        )
    records = list(tracker.records_dir.glob("*.json"))
    assert len(records) == 3
    assert {json.loads(path.read_text())["random_seed"] for path in records} == {17, 42, 73}


def test_allows_legitimate_model_parameters_and_latency_metrics(tracker: ExperimentTracker) -> None:
    handle = tracker.start_run(
        model_name="lightweight_huggingface",
        hyperparameters={
            "max_tokens": 128,
            "tokenizer": "distilbert-base-uncased",
            "input_max_length": 256,
            "lowercase_text": True,
            "nested": {"max_tokens": 64},
        },
        random_seed=42,
        dataset_fingerprint="sha256:0123456789abcdef",
        library_versions={"transformers": "5.27.0"},
    )
    tracker.complete_run(
        handle,
        training_metrics={"macro_f1": 0.82, "loss": 0.37},
        validation_metrics={"macro_f1": 0.81, "latency_per_document_ms": 12.4},
        training_duration_seconds=25.0,
    )

    record = tracker.get_run_record(handle.run_id)
    assert record["hyperparameters"]["input_max_length"] == 256
    assert record["hyperparameters"]["tokenizer"] == "distilbert-base-uncased"
    assert record["validation_metrics"]["latency_per_document_ms"] == 12.4


@pytest.mark.parametrize(
    "sensitive_key",
    [
        "raw_document",
        "document_text",
        "file_content",
        "api_key",
        "access_token",
        "customer_email",
        "employee_id",
        "personal_payload",
    ],
)
def test_recursively_rejects_sensitive_metadata_keys(
    tracker: ExperimentTracker, sensitive_key: str
) -> None:
    with pytest.raises(TrackingError):
        tracker.start_run(
            model_name="classifier",
            hyperparameters={"nested": {sensitive_key: "private-value"}},
            random_seed=42,
            dataset_fingerprint="sha256:0123456789abcdef",
        )


@pytest.mark.parametrize(
    ("hyperparameters", "fingerprint"),
    [
        ({"document_text": "customer invoice body"}, "hash"),
        ({"api_key": "private-value"}, "hash"),
        ({"C": 1.0}, "sk-abcdefghijklmnop"),
    ],
)
def test_rejects_text_or_secret_like_metadata(
    tracker: ExperimentTracker, hyperparameters: dict, fingerprint: str
) -> None:
    with pytest.raises(TrackingError):
        tracker.start_run(
            model_name="classifier",
            hyperparameters=hyperparameters,
            random_seed=42,
            dataset_fingerprint=fingerprint,
        )


@pytest.mark.parametrize(
    ("training", "validation"),
    [
        ({"test_macro_f1": 0.8}, {"macro_f1": 0.8}),
        ({"macro_f1": float("nan")}, {"macro_f1": 0.8}),
        ({"macro_f1": True}, {"macro_f1": 0.8}),
        ({"macro_f1": 1.01}, {"macro_f1": 0.8}),
        ({"loss": -0.01}, {"macro_f1": 0.8}),
        ({"macro_f1": 0.8}, {"latency_per_document_ms": -1.0}),
        ({"macro_f1": 0.8}, {"latency_per_document_ms": float("inf")}),
    ],
)
def test_rejects_invalid_or_test_metrics(
    tracker: ExperimentTracker, training: dict, validation: dict
) -> None:
    handle = _start(tracker)
    with pytest.raises(TrackingError):
        tracker.complete_run(
            handle,
            training_metrics=training,
            validation_metrics=validation,
            training_duration_seconds=1,
        )


@pytest.mark.parametrize("duration", [-1, float("nan"), float("inf")])
def test_rejects_invalid_training_duration(tracker: ExperimentTracker, duration: float) -> None:
    handle = _start(tracker)
    with pytest.raises(TrackingError, match="training_duration_seconds"):
        tracker.complete_run(
            handle,
            training_metrics={"macro_f1": 0.8},
            validation_metrics={"macro_f1": 0.8},
            training_duration_seconds=duration,
        )


def test_test_metrics_require_explicit_final_selection(tracker: ExperimentTracker) -> None:
    handle = _start(tracker)
    with pytest.raises(TrackingError, match="only after final model selection"):
        tracker.complete_run(
            handle,
            training_metrics={"macro_f1": 0.9},
            validation_metrics={"macro_f1": 0.85},
            training_duration_seconds=1,
            final_test_metrics={"macro_f1": 0.82},
        )


def test_test_metrics_can_be_recorded_after_final_selection(tracker: ExperimentTracker) -> None:
    handle = _start(tracker)
    tracker.complete_run(
        handle,
        training_metrics={"macro_f1": 0.9},
        validation_metrics={"macro_f1": 0.85},
        training_duration_seconds=1,
        final_test_metrics={"macro_f1": 0.82},
        final_selection_complete=True,
    )
    record = json.loads((tracker.records_dir / f"{handle.run_id}.json").read_text())
    assert record["final_test_metrics"] == {"macro_f1": 0.82}


def test_prevents_overwrite_for_duplicate_run_id(tracker: ExperimentTracker, monkeypatch) -> None:
    fixed_id = uuid.UUID("00000000-0000-4000-8000-000000000001")
    monkeypatch.setattr("agentsfer.tracking.uuid.uuid4", lambda: fixed_id)
    first = _start(tracker)
    with pytest.raises(TrackingError, match="already exists"):
        _start(tracker)
    assert (tracker.records_dir / f"{first.run_id}.json").exists()


def test_prevents_completing_or_failing_a_run_twice(tracker: ExperimentTracker) -> None:
    handle = _start(tracker)
    tracker.fail_run(handle, ValueError("failure"))
    with pytest.raises(TrackingError, match="already failed"):
        tracker.fail_run(handle, ValueError("again"))
    with pytest.raises(TrackingError, match="already failed"):
        tracker.complete_run(
            handle,
            training_metrics={},
            validation_metrics={},
            training_duration_seconds=1,
        )
