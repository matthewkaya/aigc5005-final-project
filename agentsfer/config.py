"""Typed configuration loading and validation for Agentsfer."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from agentsfer.contracts import DataSplit

_OFFICIAL_CATEGORIES = frozenset(
    {
        "account_statement",
        "credit_note",
        "employment_certificate",
        "goods_received_note",
        "inventory_report",
        "invoice",
        "packing_slip",
        "payslip",
        "purchase_order",
        "quote",
        "receipt",
        "shipping_order",
        "work_order",
    }
)
_CANDIDATES = frozenset(
    {"majority_class", "tfidf_logistic_regression", "tfidf_linear_svm", "lightweight_huggingface"}
)
_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "base.yaml"


class ConfigurationError(ValueError):
    """Raised when configuration is malformed or violates project policy."""


@dataclass(frozen=True, slots=True)
class ProjectSettings:
    name: str
    random_seed: int
    language: str


@dataclass(frozen=True, slots=True)
class TestAccessSettings:
    allow_during_development: bool
    allow_for_model_selection: bool


@dataclass(frozen=True, slots=True)
class DatasetSettings:
    repository: str
    revision: str
    license: str
    text_column: str
    label_column: str
    language_column: str
    language_value: str
    split_column: str
    issuer_column: str
    source_column: str
    categories: tuple[str, ...]
    target_rows_per_category: dict[DataSplit, int]
    preserve_official_issuer_splits: bool
    test_access: TestAccessSettings


@dataclass(frozen=True, slots=True)
class ModelSettings:
    text_only: bool
    candidates: tuple[str, ...]
    pretrained_training_seeds: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ReproducibilitySettings:
    deterministic_algorithms: bool


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    primary_metric: str
    validation_macro_f1_target: float
    effective_tie_delta: float
    analyze_incorrect_predictions_minimum: int
    error_analysis_findings_minimum: int
    cpu_latency_seconds_maximum: float
    cpu_latency_batch_size: int
    cpu_latency_measurements_minimum: int
    cpu_latency_percentiles: tuple[int, ...]
    warmup_runs: int
    final_test_evaluation_only_after_selection: bool


@dataclass(frozen=True, slots=True)
class TrackingSettings:
    enabled: bool
    directory: Path
    log_metrics: bool
    log_text: bool
    log_predictions: bool


@dataclass(frozen=True, slots=True)
class RegistrySettings:
    directory: Path
    model_cards_directory: Path
    save_model_weights: bool


@dataclass(frozen=True, slots=True)
class DeploymentSettings:
    target: str
    visibility: str
    persist_user_text: bool
    log_user_text: bool


@dataclass(frozen=True, slots=True)
class AppConfig:
    project: ProjectSettings
    dataset: DatasetSettings
    models: ModelSettings
    reproducibility: ReproducibilitySettings
    evaluation: EvaluationSettings
    tracking: TrackingSettings
    registry: RegistrySettings
    deployment: DeploymentSettings


def _expect_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ConfigurationError(f"{path} must be a mapping")
    return value


def _check_keys(mapping: dict[str, Any], expected: set[str], path: str) -> None:
    missing = expected - mapping.keys()
    unknown = mapping.keys() - expected
    if missing:
        raise ConfigurationError(f"{path} is missing required keys: {', '.join(sorted(missing))}")
    if unknown:
        raise ConfigurationError(f"{path} has unknown keys: {', '.join(sorted(unknown))}")


def _override_value(raw: str, current: Any, path: str) -> Any:
    try:
        if isinstance(current, bool):
            normalized = raw.strip().lower()
            if normalized not in {"true", "false"}:
                raise ValueError("expected true or false")
            return normalized == "true"
        if isinstance(current, int):
            return int(raw)
        if isinstance(current, float):
            return float(raw)
        if isinstance(current, list):
            values = [part.strip() for part in raw.split(",") if part.strip()]
            if current and isinstance(current[0], int):
                return [int(part) for part in values]
            return values
        if isinstance(current, str):
            return raw
    except ValueError as exc:
        raise ConfigurationError(f"Invalid environment override for {path}: {exc}") from exc
    raise ConfigurationError(f"Environment override is not supported for {path}")


def _apply_environment(data: dict[str, Any], environment: dict[str, str]) -> None:
    prefix = "AGENTSFER__"
    for variable, raw in environment.items():
        if not variable.startswith(prefix):
            continue
        keys = [part.lower() for part in variable[len(prefix) :].split("__")]
        if not keys or any(not part for part in keys):
            raise ConfigurationError(f"Invalid environment variable name: {variable}")
        current: Any = data
        for key in keys[:-1]:
            if (
                not isinstance(current, dict)
                or key not in current
                or not isinstance(current[key], dict)
            ):
                raise ConfigurationError(
                    f"Unknown environment configuration path: {'.'.join(keys)}"
                )
            current = current[key]
        leaf = keys[-1]
        if not isinstance(current, dict) or leaf not in current:
            raise ConfigurationError(f"Unknown environment configuration path: {'.'.join(keys)}")
        current[leaf] = _override_value(raw, current[leaf], ".".join(keys))


def _validate(raw: dict[str, Any]) -> AppConfig:
    sections = {
        "project",
        "dataset",
        "models",
        "reproducibility",
        "evaluation",
        "tracking",
        "registry",
        "deployment",
    }
    _check_keys(raw, sections, "configuration")
    project = _expect_mapping(raw["project"], "project")
    dataset = _expect_mapping(raw["dataset"], "dataset")
    models = _expect_mapping(raw["models"], "models")
    reproducibility = _expect_mapping(raw["reproducibility"], "reproducibility")
    evaluation = _expect_mapping(raw["evaluation"], "evaluation")
    tracking = _expect_mapping(raw["tracking"], "tracking")
    registry = _expect_mapping(raw["registry"], "registry")
    deployment = _expect_mapping(raw["deployment"], "deployment")
    expected = {
        "project": {"name", "random_seed", "language"},
        "dataset": {
            "repository",
            "revision",
            "license",
            "text_column",
            "label_column",
            "language_column",
            "language_value",
            "split_column",
            "issuer_column",
            "source_column",
            "categories",
            "target_rows_per_category",
            "preserve_official_issuer_splits",
            "test_access",
        },
        "models": {"text_only", "candidates", "pretrained_training_seeds"},
        "reproducibility": {"deterministic_algorithms"},
        "evaluation": {
            "primary_metric",
            "validation_macro_f1_target",
            "effective_tie_delta",
            "analyze_incorrect_predictions_minimum",
            "error_analysis_findings_minimum",
            "cpu_latency_seconds_maximum",
            "cpu_latency_batch_size",
            "cpu_latency_measurements_minimum",
            "cpu_latency_percentiles",
            "warmup_runs",
            "final_test_evaluation_only_after_selection",
        },
        "tracking": {"enabled", "directory", "log_metrics", "log_text", "log_predictions"},
        "registry": {"directory", "model_cards_directory", "save_model_weights"},
        "deployment": {"target", "visibility", "persist_user_text", "log_user_text"},
    }
    mappings = locals()
    for section, keys in expected.items():
        _check_keys(mappings[section], keys, section)
    test_access = _expect_mapping(dataset["test_access"], "dataset.test_access")
    _check_keys(
        test_access,
        {"allow_during_development", "allow_for_model_selection"},
        "dataset.test_access",
    )

    if (
        not isinstance(project["random_seed"], int)
        or isinstance(project["random_seed"], bool)
        or project["random_seed"] < 0
    ):
        raise ConfigurationError("project.random_seed must be a non-negative integer")
    if any(
        not isinstance(project[key], str) or not project[key].strip()
        for key in ("name", "language")
    ):
        raise ConfigurationError("project.name and project.language must be non-empty strings")
    if project["language"] != "en":
        raise ConfigurationError("project.language must be 'en'")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", dataset["repository"]):
        raise ConfigurationError("dataset.repository must use the owner/name format")
    if not re.fullmatch(r"[0-9a-fA-F]{40,64}", dataset["revision"]):
        raise ConfigurationError("dataset.revision must be a pinned 40-64 character commit hash")
    if dataset["license"] != "Apache-2.0":
        raise ConfigurationError("dataset.license must remain Apache-2.0")
    if any(
        not isinstance(dataset[key], str) or not dataset[key].strip()
        for key in (
            "repository",
            "revision",
            "license",
            "text_column",
            "label_column",
            "language_column",
            "language_value",
            "split_column",
            "issuer_column",
            "source_column",
        )
    ):
        raise ConfigurationError("dataset identifiers and column names must be non-empty strings")
    categories = dataset["categories"]
    if (
        not isinstance(categories, list)
        or any(not isinstance(category, str) for category in categories)
        or len(categories) != 8
        or len(set(categories)) != len(categories)
    ):
        raise ConfigurationError("dataset.categories must contain eight unique categories")
    invalid_categories = set(categories) - _OFFICIAL_CATEGORIES
    if invalid_categories:
        raise ConfigurationError(
            f"Unsupported dataset categories: {', '.join(sorted(invalid_categories))}"
        )
    if not isinstance(dataset["target_rows_per_category"], dict):
        raise ConfigurationError(
            "dataset.target_rows_per_category must define train, validation, and test"
        )
    try:
        quotas = {
            DataSplit(key): value for key, value in dataset["target_rows_per_category"].items()
        }
    except ValueError as exc:
        raise ConfigurationError(
            "dataset.target_rows_per_category has an unsupported split"
        ) from exc
    if set(quotas) != set(DataSplit) or any(
        not isinstance(value, int) or isinstance(value, bool) or value <= 0
        for value in quotas.values()
    ):
        raise ConfigurationError(
            "dataset.target_rows_per_category requires positive train, validation, and test counts"
        )
    if not isinstance(dataset["preserve_official_issuer_splits"], bool) or any(
        not isinstance(value, bool) for value in test_access.values()
    ):
        raise ConfigurationError("dataset split policy settings must be boolean")
    if dataset["preserve_official_issuer_splits"] is not True:
        raise ConfigurationError("dataset.preserve_official_issuer_splits must be true")
    if test_access["allow_during_development"] or test_access["allow_for_model_selection"]:
        raise ConfigurationError(
            "Test data must remain inaccessible during development and model selection"
        )
    if not isinstance(models["text_only"], bool):
        raise ConfigurationError("models.text_only must be boolean")
    if models["text_only"] is not True:
        raise ConfigurationError(
            "models.text_only must be true; only document text may be model input"
        )
    if (
        not isinstance(models["candidates"], list)
        or any(not isinstance(candidate, str) for candidate in models["candidates"])
        or not set(models["candidates"]) <= _CANDIDATES
    ):
        raise ConfigurationError("models.candidates contains an unsupported model")
    if len(models["candidates"]) != len(set(models["candidates"])) or not models["candidates"]:
        raise ConfigurationError("models.candidates must be non-empty and unique")
    seeds = models["pretrained_training_seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds)
        or len(seeds) != len(set(seeds))
    ):
        raise ConfigurationError(
            "models.pretrained_training_seeds must be unique non-negative integers"
        )
    if evaluation["primary_metric"] != "macro_f1":
        raise ConfigurationError("evaluation.primary_metric must be macro_f1")
    if not isinstance(evaluation["primary_metric"], str):
        raise ConfigurationError("evaluation.primary_metric must be a string")
    for key in ("validation_macro_f1_target", "effective_tie_delta"):
        value = evaluation[key]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ConfigurationError(f"evaluation.{key} must be a finite number in [0, 1]")
    for key in (
        "analyze_incorrect_predictions_minimum",
        "error_analysis_findings_minimum",
        "cpu_latency_batch_size",
        "cpu_latency_measurements_minimum",
        "warmup_runs",
    ):
        if (
            not isinstance(evaluation[key], int)
            or isinstance(evaluation[key], bool)
            or evaluation[key] <= 0
        ):
            raise ConfigurationError(f"evaluation.{key} must be a positive integer")
    if evaluation["cpu_latency_batch_size"] != 1:
        raise ConfigurationError("evaluation.cpu_latency_batch_size must be 1")
    if (
        not isinstance(evaluation["cpu_latency_seconds_maximum"], (int, float))
        or isinstance(evaluation["cpu_latency_seconds_maximum"], bool)
        or not math.isfinite(evaluation["cpu_latency_seconds_maximum"])
        or evaluation["cpu_latency_seconds_maximum"] <= 0
    ):
        raise ConfigurationError("evaluation.cpu_latency_seconds_maximum must be positive")
    if evaluation["cpu_latency_percentiles"] != [50, 95]:
        raise ConfigurationError("evaluation.cpu_latency_percentiles must be [50, 95]")
    if evaluation["final_test_evaluation_only_after_selection"] is not True:
        raise ConfigurationError(
            "evaluation.final_test_evaluation_only_after_selection must be true"
        )
    if any(
        not isinstance(tracking[key], bool)
        for key in ("enabled", "log_metrics", "log_text", "log_predictions")
    ):
        raise ConfigurationError("tracking flags must be boolean")
    if not isinstance(tracking["directory"], str) or not tracking["directory"].strip():
        raise ConfigurationError("tracking.directory must be a non-empty path")
    if tracking["log_text"] or tracking["log_predictions"]:
        raise ConfigurationError("Tracking must not store document text or individual predictions")
    if (
        not isinstance(registry["directory"], str)
        or not isinstance(registry["model_cards_directory"], str)
        or not isinstance(registry["save_model_weights"], bool)
    ):
        raise ConfigurationError("registry paths must be strings and save_model_weights boolean")
    if any(not isinstance(deployment[key], bool) for key in ("persist_user_text", "log_user_text")):
        raise ConfigurationError("deployment privacy flags must be boolean")
    if deployment["target"] != "huggingface_spaces" or deployment["visibility"] != "public":
        raise ConfigurationError("deployment must target a public Hugging Face Space")
    if deployment["persist_user_text"] or deployment["log_user_text"]:
        raise ConfigurationError("Deployment must not persist or log submitted text")

    return AppConfig(
        project=ProjectSettings(**project),
        dataset=DatasetSettings(
            **{
                key: value
                for key, value in dataset.items()
                if key not in {"test_access", "categories", "target_rows_per_category"}
            },
            categories=tuple(categories),
            target_rows_per_category=quotas,
            test_access=TestAccessSettings(**test_access),
        ),
        models=ModelSettings(
            candidates=tuple(models["candidates"]),
            pretrained_training_seeds=tuple(seeds),
            text_only=models["text_only"],
        ),
        reproducibility=ReproducibilitySettings(**reproducibility),
        evaluation=EvaluationSettings(
            cpu_latency_percentiles=tuple(evaluation["cpu_latency_percentiles"]),
            **{key: value for key, value in evaluation.items() if key != "cpu_latency_percentiles"},
        ),
        tracking=TrackingSettings(
            directory=Path(tracking["directory"]),
            **{key: value for key, value in tracking.items() if key != "directory"},
        ),
        registry=RegistrySettings(
            directory=Path(registry["directory"]),
            model_cards_directory=Path(registry["model_cards_directory"]),
            save_model_weights=registry["save_model_weights"],
        ),
        deployment=DeploymentSettings(**deployment),
    )


def load_config(
    path: str | Path = _DEFAULT_CONFIG,
    *,
    env: dict[str, str] | None = None,
) -> AppConfig:
    """Load YAML configuration and apply ``AGENTSFER__SECTION__KEY`` overrides."""

    config_path = Path(path)
    try:
        with config_path.open(encoding="utf-8") as stream:
            parsed = yaml.safe_load(stream)
    except OSError as exc:
        raise ConfigurationError(f"Cannot read configuration file {config_path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {config_path}: {exc}") from exc
    data = _expect_mapping(parsed, "configuration")
    _apply_environment(data, dict(os.environ if env is None else env))
    try:
        return _validate(data)
    except (TypeError, KeyError) as exc:
        raise ConfigurationError(f"Invalid configuration value: {exc}") from exc
