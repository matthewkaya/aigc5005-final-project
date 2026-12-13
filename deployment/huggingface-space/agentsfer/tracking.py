"""Privacy-conscious JSON experiment tracking for Agentsfer."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentsfer.config import AppConfig
from agentsfer.contracts import validate_metric_value

_SAFE_PARAMETER_KEYS = frozenset(
    {"max_tokens", "tokenizer", "input_max_length", "lowercase_text", "latency_per_document_ms"}
)
_SENSITIVE_KEY_TOKENS = frozenset(
    {
        "text",
        "document",
        "content",
        "payload",
        "prompt",
        "input",
        "password",
        "secret",
        "credential",
        "authorization",
        "token",
        "email",
        "phone",
        "address",
        "ssn",
        "iban",
        "passport",
        "dob",
    }
)
_SENSITIVE_COMPOUND_KEYS = frozenset(
    {
        "raw_text",
        "raw_document",
        "source_text",
        "document_text",
        "file_content",
        "document_content",
        "input_text",
        "input_document",
        "input_payload",
        "user_input",
        "user_id",
        "customer_id",
        "employee_id",
        "person_name",
        "user_name",
        "customer_name",
        "employee_name",
        "first_name",
        "last_name",
        "email_address",
        "phone_number",
        "account_number",
        "social_security_number",
        "date_of_birth",
        "api_key",
        "access_token",
        "auth_token",
    }
)
_SECRET_VALUE = re.compile(
    r"(?:bearer\s+\S+|sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{20,})", re.I
)
_CSV_LOCK = threading.Lock()


class TrackingError(ValueError):
    """Raised when a run violates tracking, schema, or test-set policy."""


def is_sensitive_metadata_key(key: str) -> bool:
    """Return whether a metadata key could carry document, personal, or secret data."""

    normalized = re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")
    if normalized in _SAFE_PARAMETER_KEYS:
        return False
    if normalized in _SENSITIVE_COMPOUND_KEYS:
        return True
    parts = set(normalized.split("_"))
    return bool(parts & _SENSITIVE_KEY_TOKENS) or (
        bool(parts & {"person", "user", "customer", "employee"})
        and bool(parts & {"name", "id", "email", "phone", "address", "dob", "ssn"})
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _json_value(value: Any, path: str, *, key: str = "") -> Any:
    if key and is_sensitive_metadata_key(key):
        raise TrackingError(f"Sensitive metadata field is not allowed: {path}")
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TrackingError(f"{path} must be finite")
        return value
    if isinstance(value, str):
        if (
            len(value) > 128
            or any(character.isspace() for character in value)
            or _SECRET_VALUE.search(value)
        ):
            raise TrackingError(f"Unsafe metadata value is not allowed: {path}")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, dict):
        if any(not isinstance(name, str) for name in value):
            raise TrackingError(f"{path} keys must be strings")
        return {
            name: _json_value(item, f"{path}.{name}", key=name)
            for name, item in sorted(value.items())
        }
    raise TrackingError(f"Unsupported metadata value at {path}: {type(value).__name__}")


def _metrics(
    values: dict[str, float], name: str, *, allow_test_metric_names: bool = False
) -> dict[str, float]:
    if not isinstance(values, dict) or any(not isinstance(key, str) for key in values):
        raise TrackingError(f"{name} must be a mapping of metric names to numeric values")
    if not allow_test_metric_names and any("test" in key.casefold() for key in values):
        raise TrackingError("Test-set metrics are not accepted as training or validation metrics")
    result: dict[str, float] = {}
    for key, value in values.items():
        if not key.strip() or is_sensitive_metadata_key(key):
            raise TrackingError(f"Invalid or sensitive metric name: {key!r}")
        try:
            result[key] = validate_metric_value(key, value)
        except ValueError as exc:
            raise TrackingError(str(exc)) from exc
    return result


def _config_json_value(value: Any) -> Any:
    """Normalize already validated configuration values for stable hashing."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _config_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_config_json_value(item) for item in value]
    raise TrackingError(f"Unsupported configuration value: {type(value).__name__}")


def configuration_fingerprint(config: AppConfig) -> str:
    """Return a stable SHA-256 fingerprint of the typed configuration."""

    raw = asdict(config)
    canonical = _config_json_value(raw)
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _installed_library_versions() -> dict[str, str]:
    """Capture versions from installed package metadata without importing ML stacks."""

    versions = {"python": sys.version.split()[0]}
    for distribution in ("numpy", "scikit-learn", "torch", "transformers", "datasets", "PyYAML"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _atomic_json(path: Path, record: dict[str, Any], *, exclusive: bool = False) -> None:
    encoded = json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise TrackingError(f"Experiment run already exists: {path.stem}") from exc
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class RunHandle:
    """Identifier returned when a run record is created."""

    run_id: str


class ExperimentTracker:
    """Write immutable-identity run records and rebuild a compact CSV index."""

    def __init__(
        self,
        config: AppConfig,
        *,
        records_dir: str | Path | None = None,
        results_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.records_dir = Path(records_dir or config.tracking.directory)
        self.results_path = Path(results_path or "reports/results.csv")
        self._config_fingerprint = configuration_fingerprint(config)
        self.records_dir.mkdir(parents=True, exist_ok=True)
        self.results_path.parent.mkdir(parents=True, exist_ok=True)

    def start_run(
        self,
        *,
        model_name: str,
        hyperparameters: dict[str, Any],
        random_seed: int,
        dataset_fingerprint: str,
        campaign_id: str | None = None,
        library_versions: dict[str, str] | None = None,
    ) -> RunHandle:
        """Persist a running record before training begins; no input text is accepted."""

        if not self.config.tracking.enabled:
            raise TrackingError("Experiment tracking is disabled in configuration")
        if (
            not isinstance(model_name, str)
            or not model_name.strip()
            or len(model_name) > 128
            or any(character.isspace() for character in model_name)
            or _SECRET_VALUE.search(model_name)
        ):
            raise TrackingError("model_name must be a non-empty short identifier")
        if not isinstance(random_seed, int) or isinstance(random_seed, bool) or random_seed < 0:
            raise TrackingError("random_seed must be a non-negative integer")
        if not isinstance(dataset_fingerprint, str) or not dataset_fingerprint.strip():
            raise TrackingError("dataset_fingerprint must be provided")
        if campaign_id is not None and (
            not isinstance(campaign_id, str)
            or not campaign_id
            or any(
                character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                for character in campaign_id
            )
        ):
            raise TrackingError(
                "campaign_id must contain only letters, digits, hyphens, or underscores"
            )
        if not isinstance(hyperparameters, dict):
            raise TrackingError("hyperparameters must be a metadata mapping")
        safe_hyperparameters = _json_value(hyperparameters, "hyperparameters")
        safe_versions = _json_value(
            _installed_library_versions() if library_versions is None else library_versions,
            "library_versions",
        )
        if not isinstance(safe_versions, dict) or any(
            not isinstance(value, str) for value in safe_versions.values()
        ):
            raise TrackingError("library_versions must map package names to version strings")
        if (
            _SECRET_VALUE.search(dataset_fingerprint)
            or len(dataset_fingerprint) > 256
            or any(character.isspace() for character in dataset_fingerprint)
        ):
            raise TrackingError("dataset_fingerprint must be a safe, bounded identifier")
        run_id = str(uuid.uuid4())
        try:
            uuid.UUID(run_id)
        except ValueError as exc:  # defensive; UUID generator should always return valid IDs
            raise TrackingError("Could not generate a valid run ID") from exc
        record = {
            "run_id": run_id,
            "status": "running",
            "started_at_utc": _utc_now(),
            "ended_at_utc": None,
            "model_name": model_name,
            "campaign_id": campaign_id,
            "hyperparameters": safe_hyperparameters,
            "random_seed": random_seed,
            "dataset_revision": self.config.dataset.revision,
            "dataset_fingerprint": dataset_fingerprint,
            "configuration_fingerprint": self._config_fingerprint,
            "training_metrics": {},
            "validation_metrics": {},
            "final_test_metrics": None,
            "training_duration_seconds": None,
            "library_versions": safe_versions,
            "failure_type": None,
            "registered_model_version": None,
            "external_model_revision": None,
        }
        self._save(record, exclusive=True)
        return RunHandle(run_id=run_id)

    def complete_run(
        self,
        handle: RunHandle,
        *,
        training_metrics: dict[str, float],
        validation_metrics: dict[str, float],
        training_duration_seconds: float,
        library_versions: dict[str, str] | None = None,
        final_test_metrics: dict[str, float] | None = None,
        final_selection_complete: bool = False,
        registered_model_version: str | None = None,
        external_model_revision: str | None = None,
    ) -> None:
        """Mark success and store aggregate metrics; test metrics need explicit final release."""

        record = self._read(handle)
        if record["status"] != "running":
            raise TrackingError(f"Run {handle.run_id} is already {record['status']}")
        record["training_metrics"] = _metrics(training_metrics, "training_metrics")
        record["validation_metrics"] = _metrics(validation_metrics, "validation_metrics")
        try:
            record["training_duration_seconds"] = validate_metric_value(
                "training_duration_seconds", training_duration_seconds
            )
        except ValueError as exc:
            raise TrackingError(str(exc)) from exc
        if library_versions is not None:
            versions = _json_value(library_versions, "library_versions")
            if not isinstance(versions, dict) or any(
                not isinstance(v, str) for v in versions.values()
            ):
                raise TrackingError("library_versions must map package names to version strings")
            record["library_versions"] = versions
        if registered_model_version is not None:
            if not isinstance(registered_model_version, str) or not re.fullmatch(
                r"v\d{4,}", registered_model_version
            ):
                raise TrackingError("registered_model_version must be an immutable version ID")
            record["registered_model_version"] = registered_model_version
        if external_model_revision is not None:
            if not isinstance(external_model_revision, str) or not re.fullmatch(
                r"[0-9a-f]{40}", external_model_revision
            ):
                raise TrackingError("external_model_revision must be a pinned Hub commit hash")
            record["external_model_revision"] = external_model_revision
        if final_test_metrics is not None:
            if (
                not final_selection_complete
                or not self.config.evaluation.final_test_evaluation_only_after_selection
            ):
                raise TrackingError("Test metrics may be recorded only after final model selection")
            record["final_test_metrics"] = _metrics(
                final_test_metrics, "final_test_metrics", allow_test_metric_names=True
            )
        record["status"] = "succeeded"
        record["ended_at_utc"] = _utc_now()
        self._save(record)

    def fail_run(self, handle: RunHandle, error: BaseException) -> None:
        """Record failure type only; exception messages may contain user data or secrets."""

        record = self._read(handle)
        if record["status"] != "running":
            raise TrackingError(f"Run {handle.run_id} is already {record['status']}")
        record["status"] = "failed"
        record["ended_at_utc"] = _utc_now()
        record["failure_type"] = type(error).__name__
        self._save(record)

    def get_run_record(self, run_id: str) -> dict[str, Any]:
        """Read one persisted run record by its UUID for audit/report generation."""

        return self._read(RunHandle(run_id=run_id))

    def list_campaign_runs(self, campaign_id: str) -> tuple[dict[str, Any], ...]:
        """Return the persisted records associated with one validation campaign."""

        if not isinstance(campaign_id, str) or not campaign_id:
            raise TrackingError("campaign_id must be a non-empty string")
        records = []
        for path in sorted(self.records_dir.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise TrackingError(f"Cannot read experiment run {path.stem}") from exc
            if isinstance(record, dict) and record.get("campaign_id") == campaign_id:
                if record.get("run_id") != path.stem:
                    raise TrackingError(f"Experiment run identity does not match {path.name}")
                records.append(record)
        return tuple(records)

    def _record_path(self, handle: RunHandle) -> Path:
        try:
            parsed = uuid.UUID(handle.run_id)
        except (ValueError, AttributeError) as exc:
            raise TrackingError("Invalid run handle") from exc
        return self.records_dir / f"{parsed}.json"

    def _read(self, handle: RunHandle) -> dict[str, Any]:
        path = self._record_path(handle)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TrackingError(f"Cannot read experiment run {handle.run_id}") from exc
        if not isinstance(record, dict):
            raise TrackingError(f"Experiment run {handle.run_id} is not a JSON object")
        if record.get("run_id") != handle.run_id:
            raise TrackingError("Experiment record identity does not match handle")
        return record

    def _save(self, record: dict[str, Any], *, exclusive: bool = False) -> None:
        path = self.records_dir / f"{record['run_id']}.json"
        _atomic_json(path, record, exclusive=exclusive)
        self._write_csv()

    def _write_csv(self) -> None:
        fields = [
            "run_id",
            "status",
            "started_at_utc",
            "ended_at_utc",
            "model_name",
            "campaign_id",
            "random_seed",
            "dataset_revision",
            "dataset_fingerprint",
            "configuration_fingerprint",
            "training_metrics",
            "validation_metrics",
            "final_test_metrics",
            "training_duration_seconds",
            "library_versions",
            "failure_type",
            "registered_model_version",
            "external_model_revision",
        ]
        rows: list[dict[str, Any]] = []
        for path in sorted(self.records_dir.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise TrackingError(f"Cannot index experiment record {path.name}") from exc
            row = {field: record.get(field) for field in fields}
            for field in (
                "training_metrics",
                "validation_metrics",
                "final_test_metrics",
                "library_versions",
            ):
                row[field] = "" if row[field] is None else json.dumps(row[field], sort_keys=True)
            rows.append(row)
        with _CSV_LOCK:
            temporary = self.results_path.with_suffix(f".{uuid.uuid4().hex}.tmp")
            try:
                with temporary.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                temporary.replace(self.results_path)
            finally:
                temporary.unlink(missing_ok=True)
