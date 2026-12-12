"""Persistent validation campaign evidence and selection verification."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from agentsfer.card import ModelCardError, ModelCardGenerator
from agentsfer.config import AppConfig
from agentsfer.contracts import validate_metric_value
from agentsfer.evaluate import FrozenSelection
from agentsfer.registry import RegistryError, VersionedModelRegistry
from agentsfer.tracking import (
    ExperimentTracker,
    configuration_fingerprint,
)

_CAMPAIGN_ID = re.compile(r"^[A-Za-z0-9_-]+$")


class CampaignError(RuntimeError):
    """Raised when persisted validation campaign evidence is incomplete or inconsistent."""


def _safe_card_path(relative_path: Any, root: str | Path) -> Path:
    if not isinstance(relative_path, str) or "\\" in relative_path:
        raise CampaignError("Campaign model card path is not a safe relative path")
    candidate = PurePosixPath(relative_path)
    if (
        candidate.is_absolute()
        or not candidate.parts
        or candidate.as_posix() != relative_path
        or any(part in {"", ".", ".."} for part in candidate.parts)
    ):
        raise CampaignError("Campaign model card path is not a safe relative path")
    resolved_root = Path(root).resolve()
    resolved = resolved_root.joinpath(*candidate.parts).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise CampaignError("Campaign model card path escapes its configured directory")
    return resolved


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _seal(record: dict[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in record.items() if key != "record_sha256"}
    return {**body, "record_sha256": _digest(body)}


def _verify_seal(record: dict[str, Any]) -> None:
    recorded = record.get("record_sha256")
    body = {key: value for key, value in record.items() if key != "record_sha256"}
    if (
        not isinstance(recorded, str)
        or not hashlib.sha256(_canonical_bytes(body)).hexdigest() == recorded
    ):
        raise CampaignError("Validation campaign record checksum is invalid")


def _atomic_write(path: Path, record: dict[str, Any], *, exclusive: bool = False) -> None:
    payload = json.dumps(_seal(record), indent=2, sort_keys=True, allow_nan=False) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise CampaignError(f"Validation campaign already exists: {path.stem}") from exc
        else:
            temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _campaign_lock(path: Path):
    lock_path = path.with_suffix(path.suffix + ".lock")
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise CampaignError("A campaign update is already active or needs manual recovery") from exc
    try:
        yield
    finally:
        os.close(descriptor)
        lock_path.unlink(missing_ok=True)


class ValidationCampaignStore:
    """Persist validation runs and a checksummed, validation-derived selection."""

    def __init__(self, reports_dir: str | Path = "reports") -> None:
        self.root = Path(reports_dir) / "campaigns"

    def path_for(self, campaign_id: str) -> Path:
        if not isinstance(campaign_id, str) or not _CAMPAIGN_ID.fullmatch(campaign_id):
            raise CampaignError(
                "campaign_id must contain only letters, digits, hyphens, or underscores"
            )
        return self.root / f"{campaign_id}.json"

    def begin(
        self,
        campaign_id: str,
        *,
        candidates: tuple[str, ...],
        seeds: tuple[int, ...],
        dataset_fingerprint: str,
        configuration_fingerprint_value: str,
        tie_delta: float,
    ) -> None:
        if not candidates or len(set(candidates)) != len(candidates):
            raise CampaignError("Campaign candidates must be non-empty and unique")
        if not seeds or len(set(seeds)) != len(seeds):
            raise CampaignError("Campaign seeds must be non-empty and unique")
        if not dataset_fingerprint or not configuration_fingerprint_value:
            raise CampaignError("Campaign fingerprints must be present")
        if not math.isfinite(tie_delta) or tie_delta < 0:
            raise CampaignError("Campaign tie tolerance must be finite and non-negative")
        path = self.path_for(campaign_id)
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_write(
            path,
            {
                "schema_version": 1,
                "campaign_id": campaign_id,
                "status": "running",
                "created_at_utc": datetime.now(UTC).isoformat(),
                "candidates": list(candidates),
                "seeds": list(seeds),
                "dataset_fingerprint": dataset_fingerprint,
                "configuration_fingerprint": configuration_fingerprint_value,
                "tie_delta": tie_delta,
                "runs": [],
                "selection": None,
                "failure_type": None,
            },
            exclusive=True,
        )

    def record_registered_run(
        self,
        campaign_id: str,
        run_record: dict[str, Any],
        registry: VersionedModelRegistry,
    ) -> None:
        version = run_record.get("registered_model_version")
        run_id = run_record.get("run_id")
        if run_record.get("status") != "succeeded" or not version or not run_id:
            raise CampaignError("Only successful registered runs can enter campaign evidence")
        try:
            registry.verify(version)
            metadata = registry.metadata(version)
            manifest_digest = hashlib.sha256(
                (registry.root / version / "manifest.json").read_bytes()
            ).hexdigest()
        except (OSError, RegistryError) as exc:
            raise CampaignError("Registered model failed integrity verification") from exc
        if (
            metadata.get("experiment_id") != run_id
            or metadata.get("model_name") != run_record.get("model_name")
            or metadata.get("dataset_fingerprint") != run_record.get("dataset_fingerprint")
        ):
            raise CampaignError("Registry metadata does not match the successful experiment")
        entry = {
            "run_id": run_id,
            "model_id": run_record["model_name"],
            "seed": run_record["random_seed"],
            "registry_version": version,
            "validation_metrics": run_record["validation_metrics"],
            "artifact_manifest_sha256": manifest_digest,
            "card_status": "pending",
            "card_path": None,
            "card_sha256": None,
            "card_failure_type": None,
        }

        def update(record: dict[str, Any]) -> None:
            if record["status"] != "running":
                raise CampaignError("Runs can only be added to a running validation campaign")
            if any(
                item["run_id"] == run_id
                or (item["model_id"], item["seed"]) == (entry["model_id"], entry["seed"])
                for item in record["runs"]
            ):
                raise CampaignError("Duplicate model/seed run in validation campaign")
            record["runs"].append(entry)

        self._update(campaign_id, update)

    def mark_card_complete(
        self,
        campaign_id: str,
        run_id: str,
        card_path: Path,
        card_content: str,
        *,
        card_root: str | Path,
    ) -> None:
        root = Path(card_root).resolve()
        resolved = Path(card_path).resolve()
        try:
            relative = resolved.relative_to(root).as_posix()
        except ValueError as exc:
            raise CampaignError(
                "Model card path must remain inside its configured directory"
            ) from exc
        _safe_card_path(relative, root)
        digest = hashlib.sha256(card_content.encode("utf-8")).hexdigest()

        def update(record: dict[str, Any]) -> None:
            if record["status"] not in {"running", "card_recovery_required"}:
                raise CampaignError("Cards can only be updated in an incomplete campaign")
            entry = self._find_run(record, run_id)
            entry["card_status"] = "complete"
            entry["card_path"] = relative
            entry["card_sha256"] = digest
            entry["card_failure_type"] = None

        self._update(campaign_id, update)

    def mark_card_failed(self, campaign_id: str, run_id: str, error: BaseException) -> None:
        def update(record: dict[str, Any]) -> None:
            if record["status"] not in {"running", "card_recovery_required"}:
                raise CampaignError("Cards can only be updated in an incomplete campaign")
            entry = self._find_run(record, run_id)
            entry["card_status"] = "failed"
            entry["card_failure_type"] = type(error).__name__
            record["failure_type"] = type(error).__name__

        self._update(campaign_id, update)

    def require_card_recovery(self, campaign_id: str, error: BaseException) -> None:
        def update(record: dict[str, Any]) -> None:
            if record["status"] != "running":
                raise CampaignError("Only a running campaign can require card recovery")
            record["status"] = "card_recovery_required"
            record["failure_type"] = type(error).__name__

        self._update(campaign_id, update)

    def mark_training_failed(self, campaign_id: str, error: BaseException) -> None:
        def update(record: dict[str, Any]) -> None:
            if record["status"] not in {"running", "card_recovery_required"}:
                raise CampaignError("Cannot fail a completed validation campaign")
            record["status"] = "training_failed"
            record["failure_type"] = type(error).__name__

        self._update(campaign_id, update)

    def recover_cards(
        self,
        campaign_id: str,
        *,
        config: AppConfig,
        tracker: ExperimentTracker,
        registry: VersionedModelRegistry,
        cards: ModelCardGenerator,
        dataset_fingerprint: str | None = None,
    ) -> FrozenSelection:
        record = self._read(campaign_id)
        if record["status"] != "card_recovery_required":
            raise CampaignError("Only a campaign awaiting card recovery can be recovered")
        if dataset_fingerprint is None:
            dataset_fingerprint = record.get("dataset_fingerprint")
        if not isinstance(dataset_fingerprint, str) or not dataset_fingerprint:
            raise CampaignError("Campaign dataset fingerprint is missing")
        self._verify_run_records(
            record, config, tracker, registry, dataset_fingerprint, require_cards=False
        )
        for entry in record["runs"]:
            if entry["card_status"] == "complete":
                continue
            try:
                rendered = cards.render(entry["registry_version"])
                target = (cards.output_dir / f"{entry['registry_version']}.md").resolve()
                if target.exists():
                    if target.read_text(encoding="utf-8") != rendered:
                        raise CampaignError("Existing model card differs from verified evidence")
                    card_path = target
                else:
                    card_path = cards.generate(entry["registry_version"])
                content = Path(card_path).read_text(encoding="utf-8")
                self.mark_card_complete(
                    campaign_id,
                    entry["run_id"],
                    Path(card_path),
                    content,
                    card_root=cards.output_dir,
                )
            except Exception as exc:
                self.mark_card_failed(campaign_id, entry["run_id"], exc)
                raise CampaignError(
                    f"Model card recovery failed for run {entry['run_id']}: {type(exc).__name__}"
                ) from exc
        return self.complete(
            campaign_id,
            config=config,
            tracker=tracker,
            registry=registry,
            cards=cards,
            dataset_fingerprint=dataset_fingerprint,
        )

    def complete(
        self,
        campaign_id: str,
        *,
        config: AppConfig,
        tracker: ExperimentTracker,
        registry: VersionedModelRegistry,
        cards: ModelCardGenerator,
        dataset_fingerprint: str,
    ) -> FrozenSelection:
        def update(record: dict[str, Any]) -> None:
            if record["status"] not in {"running", "card_recovery_required"}:
                raise CampaignError("Campaign cannot be completed from its current state")
            selection = self._verify_run_records(
                record,
                config,
                tracker,
                registry,
                dataset_fingerprint,
                require_cards=True,
                cards=cards,
            )
            record["status"] = "completed"
            record["completed_at_utc"] = datetime.now(UTC).isoformat()
            record["selection"] = selection
            record["selection_sha256"] = _digest(selection)
            record["failure_type"] = None

        self._update(campaign_id, update)
        return self.load_completed(
            campaign_id,
            config=config,
            tracker=tracker,
            registry=registry,
            cards=cards,
            dataset_fingerprint=dataset_fingerprint,
            require_configured_seeds=False,
        )

    def load_completed(
        self,
        campaign_id: str,
        *,
        config: AppConfig,
        tracker: ExperimentTracker,
        registry: VersionedModelRegistry,
        cards: ModelCardGenerator,
        dataset_fingerprint: str,
        require_configured_seeds: bool = True,
    ) -> FrozenSelection:
        record = self._read(campaign_id)
        if record.get("status") != "completed":
            raise CampaignError("Validation campaign is not complete")
        expected_configuration = configuration_fingerprint(config)
        if record.get("configuration_fingerprint") != expected_configuration:
            raise CampaignError("Validation campaign configuration has changed")
        if record.get("dataset_fingerprint") != dataset_fingerprint:
            raise CampaignError("Validation campaign dataset fingerprint does not match")
        if record.get("candidates") != list(config.models.candidates):
            raise CampaignError("Validation campaign candidates do not match configuration")
        if require_configured_seeds and record.get("seeds") != list(
            config.models.pretrained_training_seeds
        ):
            raise CampaignError("Validation campaign seeds do not match configuration")
        recomputed = self._verify_run_records(
            record, config, tracker, registry, dataset_fingerprint, require_cards=True, cards=cards
        )
        if record.get("selection_sha256") != _digest(record.get("selection")):
            raise CampaignError("Frozen selection checksum is invalid")
        if record.get("selection") != recomputed:
            raise CampaignError("Frozen selection differs from tracked validation evidence")
        return FrozenSelection(
            model_id=recomputed["model_id"],
            validation_means=recomputed["validation_means"],
            validation_aggregates=recomputed["validation_aggregates"],
            validation_results=recomputed["validation_results"],
            tie_delta=recomputed["tie_delta"],
            registry_version=recomputed["registry_version"],
            run_id=recomputed["run_id"],
            campaign_id=campaign_id,
            dataset_fingerprint=dataset_fingerprint,
            configuration_fingerprint=expected_configuration,
            evidence_sha256=record["record_sha256"],
        )

    def _verify_run_records(
        self,
        record: dict[str, Any],
        config: AppConfig,
        tracker: ExperimentTracker,
        registry: VersionedModelRegistry,
        dataset_fingerprint: str,
        *,
        require_cards: bool,
        cards: ModelCardGenerator | None = None,
    ) -> dict[str, Any]:
        candidates = record.get("candidates")
        seeds = record.get("seeds")
        if candidates != list(config.models.candidates) or not isinstance(seeds, list) or not seeds:
            raise CampaignError("Campaign candidate or seed plan is invalid")
        if record.get("dataset_fingerprint") != dataset_fingerprint:
            raise CampaignError("Campaign dataset fingerprint does not match")
        if record.get("configuration_fingerprint") != configuration_fingerprint(config):
            raise CampaignError("Campaign configuration fingerprint does not match")
        if record.get("tie_delta") != config.evaluation.effective_tie_delta:
            raise CampaignError("Campaign tie tolerance does not match configuration")
        entries = record.get("runs")
        if not isinstance(entries, list):
            raise CampaignError("Campaign run evidence is malformed")
        expected_pairs = {(model_id, seed) for model_id in candidates for seed in seeds}
        if len(entries) != len(expected_pairs):
            raise CampaignError("Campaign is missing required candidate/seed runs")
        by_pair: dict[tuple[str, int], tuple[dict[str, Any], dict[str, Any]]] = {}
        tracked = tracker.list_campaign_runs(record["campaign_id"])
        if len(tracked) != len(expected_pairs):
            raise CampaignError("Tracked campaign run count does not match the required plan")
        tracked_by_id = {item.get("run_id"): item for item in tracked}
        if len(tracked_by_id) != len(tracked):
            raise CampaignError("Duplicate tracked run identifiers in campaign")
        for entry in entries:
            if not isinstance(entry, dict):
                raise CampaignError("Campaign run entry is malformed")
            run = tracked_by_id.get(entry.get("run_id"))
            if run is None:
                raise CampaignError("Campaign references a missing experiment record")
            pair = (entry.get("model_id"), entry.get("seed"))
            if pair not in expected_pairs or pair in by_pair:
                raise CampaignError("Campaign contains an unexpected or duplicate candidate/seed")
            if (
                run.get("campaign_id") != record["campaign_id"]
                or run.get("status") != "succeeded"
                or run.get("model_name") != entry["model_id"]
                or run.get("random_seed") != entry["seed"]
                or run.get("dataset_revision") != config.dataset.revision
                or run.get("dataset_fingerprint") != dataset_fingerprint
                or run.get("configuration_fingerprint") != record["configuration_fingerprint"]
                or run.get("registered_model_version") != entry["registry_version"]
                or run.get("validation_metrics") != entry["validation_metrics"]
                or run.get("final_test_metrics") is not None
            ):
                raise CampaignError("Successful experiment record does not match campaign evidence")
            _validate_validation_metrics(entry["validation_metrics"])
            try:
                registry.verify(entry["registry_version"])
                metadata = registry.metadata(entry["registry_version"])
                manifest_digest = hashlib.sha256(
                    (registry.root / entry["registry_version"] / "manifest.json").read_bytes()
                ).hexdigest()
            except (OSError, RegistryError) as exc:
                raise CampaignError("Campaign artifact failed integrity verification") from exc
            if (
                metadata.get("model_name") != entry["model_id"]
                or metadata.get("experiment_id") != entry["run_id"]
                or metadata.get("version") != entry["registry_version"]
                or metadata.get("dataset_fingerprint") != dataset_fingerprint
                or metadata.get("metrics") != entry["validation_metrics"]
                or metadata.get("library_versions") != run.get("library_versions")
                or (
                    metadata.get("artifact_type") == "huggingface_external"
                    and run.get("external_model_revision")
                    != metadata.get("external_model", {}).get("revision")
                )
                or manifest_digest != entry.get("artifact_manifest_sha256")
            ):
                raise CampaignError("Registry metadata or artifact checksum differs from campaign")
            if require_cards:
                if cards is None or entry.get("card_status") != "complete":
                    raise CampaignError("Campaign has an incomplete model card")
                if not isinstance(entry.get("card_path"), str):
                    raise CampaignError("Campaign model card path is missing")
                relative = entry["card_path"]
                expected_relative = f"{entry['registry_version']}.md"
                if relative != expected_relative:
                    raise CampaignError(
                        "Campaign model card path is not the expected relative path"
                    )
                card_path = _safe_card_path(relative, cards.output_dir)
                expected_path = (cards.output_dir / expected_relative).resolve()
                try:
                    card_text = card_path.read_text(encoding="utf-8")
                    rendered = cards.render(entry["registry_version"])
                except (OSError, ModelCardError) as exc:
                    raise CampaignError("Campaign model card is missing or invalid") from exc
                if (
                    card_path != expected_path
                    or card_text != rendered
                    or hashlib.sha256(card_text.encode("utf-8")).hexdigest()
                    != entry.get("card_sha256")
                ):
                    raise CampaignError("Campaign model card differs from verified evidence")
            by_pair[pair] = (entry, run)
        if set(by_pair) != expected_pairs or set(tracked_by_id) != {
            entry["run_id"] for entry in entries
        }:
            raise CampaignError("Campaign contains missing or extra experiment runs")
        return _selection_from_entries(record, entries, config)

    def _read(self, campaign_id: str) -> dict[str, Any]:
        path = self.path_for(campaign_id)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CampaignError(f"Cannot read validation campaign {campaign_id}") from exc
        if not isinstance(record, dict) or record.get("campaign_id") != campaign_id:
            raise CampaignError("Validation campaign identity is invalid")
        _verify_seal(record)
        return record

    def _update(self, campaign_id: str, mutate) -> None:
        path = self.path_for(campaign_id)
        with _campaign_lock(path):
            record = self._read(campaign_id)
            mutate(record)
            _atomic_write(path, record)

    @staticmethod
    def _find_run(record: dict[str, Any], run_id: str) -> dict[str, Any]:
        matches = [entry for entry in record["runs"] if entry.get("run_id") == run_id]
        if len(matches) != 1:
            raise CampaignError("Campaign run record is missing or duplicated")
        return matches[0]


def _validate_validation_metrics(metrics: Any) -> None:
    if not isinstance(metrics, dict) or not {"macro_f1", "latency_per_document_ms"} <= set(metrics):
        raise CampaignError("Validation metrics are missing required selection metrics")
    if any("test" in key.casefold() for key in metrics):
        raise CampaignError("Held-out metrics cannot be used for validation model selection")
    for key, value in metrics.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise CampaignError("Validation metrics must be finite numeric values")
        try:
            validate_metric_value(key, value)
        except ValueError as exc:
            raise CampaignError(f"Invalid validation metric {key}") from exc


def _selection_from_entries(
    record: dict[str, Any], entries: list[dict[str, Any]], config: AppConfig
) -> dict[str, Any]:
    by_model: dict[str, list[dict[str, Any]]] = {model: [] for model in record["candidates"]}
    for entry in entries:
        by_model[entry["model_id"]].append(entry)
    aggregates: dict[str, dict[str, dict[str, float]]] = {}
    means: dict[str, float] = {}
    latency_means: dict[str, float] = {}
    for model_id, runs in by_model.items():
        if len(runs) != len(record["seeds"]):
            raise CampaignError(f"Candidate {model_id} does not have every required seed")
        runs.sort(key=lambda item: record["seeds"].index(item["seed"]))
        metric_names = set(runs[0]["validation_metrics"])
        if any(set(run["validation_metrics"]) != metric_names for run in runs):
            raise CampaignError(f"Candidate {model_id} has inconsistent validation metrics")
        aggregates[model_id] = {
            name: {
                "mean": statistics.mean(run["validation_metrics"][name] for run in runs),
                "std": (
                    statistics.stdev(run["validation_metrics"][name] for run in runs)
                    if len(runs) > 1
                    else 0.0
                ),
            }
            for name in sorted(metric_names)
        }
        means[model_id] = aggregates[model_id][config.evaluation.primary_metric]["mean"]
        latency_means[model_id] = aggregates[model_id]["latency_per_document_ms"]["mean"]
    best = max(means.values())
    tied = [
        model_id
        for model_id, score in means.items()
        if best - score <= config.evaluation.effective_tie_delta
    ]
    selected_model = min(tied, key=lambda model_id: (latency_means[model_id], model_id))
    candidate_runs = by_model[selected_model]
    best_seed_score = max(run["validation_metrics"]["macro_f1"] for run in candidate_runs)
    representative = min(
        (
            run
            for run in candidate_runs
            if best_seed_score - run["validation_metrics"]["macro_f1"]
            <= config.evaluation.effective_tie_delta
        ),
        key=lambda run: (run["validation_metrics"]["latency_per_document_ms"], run["seed"]),
    )
    return {
        "model_id": selected_model,
        "registry_version": representative["registry_version"],
        "run_id": representative["run_id"],
        "validation_means": means,
        "validation_aggregates": aggregates,
        "validation_results": {
            model_id: [
                {
                    "seed": run["seed"],
                    "run_id": run["run_id"],
                    "registry_version": run["registry_version"],
                    "metrics": run["validation_metrics"],
                }
                for run in by_model[model_id]
            ]
            for model_id in record["candidates"]
        },
        "tie_delta": config.evaluation.effective_tie_delta,
    }
