"""Generate privacy-conscious Markdown cards for verified model versions."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from html import escape
from pathlib import Path
from typing import Any

from agentsfer.config import AppConfig
from agentsfer.contracts import validate_metric_value
from agentsfer.registry import RegistryError, VersionedModelRegistry
from agentsfer.tracking import (
    ExperimentTracker,
    TrackingError,
    _json_value,
    configuration_fingerprint,
    is_sensitive_metadata_key,
)

_VERSION_PATTERN = re.compile(r"^v\d{4,}$")


class ModelCardError(ValueError):
    """Raised when card inputs are missing, inconsistent, or unsafe."""


def _sanitize_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ModelCardError(f"{field} must be a mapping")
    if any(is_sensitive_metadata_key(key) for key in value):
        raise ModelCardError(f"{field} contains a sensitive field")
    try:
        sanitized = _json_value(dict(value), field)
    except TrackingError as exc:
        raise ModelCardError(f"{field} contains unsafe or private metadata") from exc
    if not isinstance(sanitized, dict):
        raise ModelCardError(f"{field} must be a mapping")
    return sanitized


def _json_block(value: Mapping[str, Any]) -> str:
    serialized = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True)
    # Prevent embedded metadata from ending a Markdown code fence.
    return serialized.replace("`", "\\u0060")


def _md_inline(value: str) -> str:
    escaped = escape(value, quote=False)
    for character in ("|", "`", "*", "_", "[", "]"):
        escaped = escaped.replace(character, f"\\{character}")
    return escaped


def _metric_table(metrics: Mapping[str, Any]) -> str:
    if not metrics:
        return "Not recorded."
    lines = ["| Metric | Value |", "|---|---:|"]
    for name, value in sorted(metrics.items()):
        if not isinstance(name, str) or not name.strip() or is_sensitive_metadata_key(name):
            raise ModelCardError("Metric names contain unsafe metadata")
        try:
            validate_metric_value(name, value)
        except ValueError as exc:
            raise ModelCardError(f"Recorded metric {name!r} is invalid: {exc}") from exc
        safe_name = _md_inline(name.replace("\n", " ").replace("\r", " "))
        lines.append(f"| {safe_name} | {value:.6g} |")
    return "\n".join(lines)


def _metrics_match(
    registered: Mapping[str, Any], recorded_groups: tuple[Mapping[str, Any], ...]
) -> bool:
    if not registered:
        return True
    for group in recorded_groups:
        if all(
            key in group
            and isinstance(group[key], (int, float))
            and math.isclose(float(value), float(group[key]), rel_tol=0.0, abs_tol=1e-12)
            for key, value in registered.items()
        ):
            return True
    return False


class ModelCardGenerator:
    """Build a card only from checksum-verified registry and recorded run data."""

    def __init__(
        self,
        config: AppConfig,
        registry: VersionedModelRegistry,
        tracker: ExperimentTracker,
        *,
        output_dir: str | Path | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.tracker = tracker
        self.output_dir = Path(
            output_dir if output_dir is not None else config.registry.model_cards_directory
        )

    def render(self, version: str) -> str:
        """Return Markdown for an explicitly selected registry version."""

        if not isinstance(version, str) or not _VERSION_PATTERN.fullmatch(version):
            raise ModelCardError("Select an explicit version such as 'v0001'")
        try:
            self.registry.verify(version)
            metadata = self.registry.metadata(version)
        except RegistryError as exc:
            raise ModelCardError(f"Cannot generate card for {version}: {exc}") from exc
        try:
            run = self.tracker.get_run_record(metadata["experiment_id"])
        except (TrackingError, KeyError, TypeError) as exc:
            raise ModelCardError("The registry version has no readable experiment record") from exc
        if run.get("status") != "succeeded":
            raise ModelCardError("A model card requires a successfully completed experiment")
        if run.get("dataset_revision") != metadata.get("dataset_revision") or run.get(
            "dataset_fingerprint"
        ) != metadata.get("dataset_fingerprint"):
            raise ModelCardError("Registry dataset details do not match the tracked experiment")
        if run.get("model_name") != metadata.get("model_name"):
            raise ModelCardError("Registry model name does not match the tracked experiment")
        if run.get("registered_model_version") not in (None, version):
            raise ModelCardError("Tracked run is linked to a different registry version")
        if metadata.get("artifact_type") not in {
            "classical",
            "huggingface",
            "huggingface_external",
        }:
            raise ModelCardError("Registry artifact type is missing or unsupported")
        run_seed = run.get("random_seed")
        if not isinstance(run_seed, int) or isinstance(run_seed, bool) or run_seed < 0:
            raise ModelCardError("Experiment record has no valid random seed")
        for field in ("model_name", "dataset_fingerprint", "experiment_id"):
            if not isinstance(metadata.get(field), str):
                raise ModelCardError(f"Registry metadata is missing {field}")
        _sanitize_mapping(
            {
                "model_name": metadata["model_name"],
                "dataset_fingerprint": metadata["dataset_fingerprint"],
                "experiment_id": metadata["experiment_id"],
            },
            "registry identifiers",
        )

        model_settings = _sanitize_mapping(metadata.get("model_settings"), "model_settings")
        run_hyperparameters = _sanitize_mapping(
            run.get("hyperparameters", {}), "run hyperparameters"
        )
        library_versions = _sanitize_mapping(metadata.get("library_versions"), "library_versions")
        external_model = metadata.get("external_model")
        if metadata["artifact_type"] == "huggingface_external":
            external_model = _sanitize_mapping(external_model, "external model reference")
            if not isinstance(external_model.get("repo_id"), str) or not isinstance(
                external_model.get("revision"), str
            ):
                raise ModelCardError("External model reference is incomplete")
            if run.get("external_model_revision") not in (
                None,
                external_model["revision"],
            ):
                raise ModelCardError("Tracked Hub revision does not match the registry reference")
        registry_metrics = _sanitize_mapping(metadata.get("metrics", {}), "registry metrics")
        training_metrics = _sanitize_mapping(run.get("training_metrics", {}), "training metrics")
        validation_metrics = _sanitize_mapping(
            run.get("validation_metrics", {}), "validation metrics"
        )
        final_test = run.get("final_test_metrics")
        final_test_metrics = (
            _sanitize_mapping(final_test, "final test metrics") if final_test is not None else {}
        )
        metric_groups = (training_metrics, validation_metrics, final_test_metrics)
        if not _metrics_match(registry_metrics, metric_groups):
            raise ModelCardError(
                "Registered metrics do not match any metrics in the experiment record"
            )

        same_configuration = run.get("configuration_fingerprint") == configuration_fingerprint(
            self.config
        )
        if same_configuration:
            seed_details = {
                "recorded_run_seed": run.get("random_seed"),
                "sampling_seed": self.config.project.random_seed,
                "configured_pretrained_seeds": list(self.config.models.pretrained_training_seeds),
                "deterministic_algorithms": self.config.reproducibility.deterministic_algorithms,
                "configuration_fingerprint": run.get("configuration_fingerprint"),
            }
        else:
            seed_details = {
                "recorded_run_seed": run.get("random_seed"),
                "configuration_fingerprint": run.get("configuration_fingerprint"),
            }
        seed_details = _sanitize_mapping(seed_details, "reproducibility details")
        if same_configuration:
            reproducibility_note = (
                "The current configuration matches the fingerprint recorded for this run."
            )
        else:
            reproducibility_note = (
                "Only the recorded run seed and configuration fingerprint are available; "
                "other run settings were not recorded."
            )

        categories = ", ".join(self.config.dataset.categories)
        safe_model_name = _md_inline(metadata["model_name"])
        safe_artifact_type = _md_inline(metadata["artifact_type"])
        safe_revision = _md_inline(metadata["dataset_revision"])
        safe_fingerprint = _md_inline(metadata["dataset_fingerprint"])
        registered_metrics_text = _metric_table(registry_metrics)
        training_metrics_text = _metric_table(training_metrics)
        validation_metrics_text = _metric_table(validation_metrics)
        final_test_text = _metric_table(final_test_metrics)
        model_settings_text = _json_block(model_settings) if model_settings else "Not recorded."
        hyperparameters_text = (
            _json_block(run_hyperparameters) if run_hyperparameters else "Not recorded."
        )
        library_versions_text = (
            _json_block(library_versions) if library_versions else "Not recorded."
        )
        external_model_text = (
            f"\n- **External Hub model:** `{_md_inline(external_model['repo_id'])}`"
            f" at immutable revision `{_md_inline(external_model['revision'])}`"
            if external_model is not None
            else ""
        )
        if run.get("training_duration_seconds") is None:
            duration_text = "Not recorded."
        else:
            try:
                duration = validate_metric_value(
                    "training_duration_seconds", run["training_duration_seconds"]
                )
            except ValueError as exc:
                raise ModelCardError("Experiment training duration is invalid") from exc
            duration_text = f"{duration:.6g} seconds"

        return f"""# Model card: {safe_model_name} ({version})

## Intended use

This model is an academic feasibility prototype for classifying extracted English
business-document text into: {categories}. It may support human review and downstream
organization or routing decisions. It is not intended for autonomous business actions,
legal or financial decisions, or production use without domain-specific validation.
Do not submit confidential, personal, or customer documents.

## Model

- **Registry version:** {version}
- **Model name:** {safe_model_name}
- **Artifact type:** {safe_artifact_type}
- **Experiment ID:** {metadata["experiment_id"]}
{external_model_text}

Registered model settings:

```json
{model_settings_text}
```

Experiment hyperparameters:

```json
{hyperparameters_text}
```

Library versions:

```json
{library_versions_text}
```

## Data

- **Dataset revision:** `{safe_revision}`
- **Dataset fingerprint:** `{safe_fingerprint}`
- **Language and categories:** English; {categories}.
- **Split policy:** The dataset's official issuer-held-out train, validation, and test
  partitions are preserved. Test results, when present below, are final-evaluation
  results only.

The dataset contains synthetic/generated business documents. It may not represent real
organization terminology, document quality, or operational workflows. Synthetic examples
do not establish privacy safety or real-world representativeness.

## Results

Registry metrics (each value must match a recorded experiment metric):

{registered_metrics_text}

Recorded training metrics:

{training_metrics_text}

Recorded validation metrics:

{validation_metrics_text}

Recorded final test metrics:

{final_test_text}

Reproducibility details:

```json
{_json_block(seed_details)}
```

{reproducibility_note}

Recorded training duration: {duration_text}

## Limits

- This prototype operates on extracted text and does not evaluate OCR or PDF extraction quality.
- Results on synthetic documents may not generalize to real companies, jurisdictions,
  languages, templates, or changing document formats.
- Issuer-held-out evaluation helps test issuer transfer but cannot establish production
  performance or cover every source/template leakage pattern.
- Metrics not present in the experiment record are reported as “Not recorded”; no result
  is inferred or estimated here.
- Predictions require human review. Do not use this model as the sole basis for financial,
  employment, legal, compliance, or other consequential decisions.
"""

    def generate(self, version: str) -> Path:
        """Atomically write a card without replacing an existing card or registry version."""

        markdown = self.render(version)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        destination = self.output_dir / f"{version}.md"
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{version}.", suffix=".tmp", dir=self.output_dir
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(markdown)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, destination)
            except FileExistsError as exc:
                raise ModelCardError(f"Model card already exists for {version}") from exc
        finally:
            temporary.unlink(missing_ok=True)
        return destination
