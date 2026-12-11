"""Load one explicit registry version and score a single document."""

from __future__ import annotations

import importlib
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentsfer.config import AppConfig, load_config
from agentsfer.contracts import Prediction
from agentsfer.registry import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    RegistryError,
    VersionedModelRegistry,
)

_VERSION_PATTERN = re.compile(r"^v(\d{4,})$")
_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
_DEFAULT_MAX_CHARACTERS = 20_000


class PredictorError(ValueError):
    """Raised when the request or the selected model cannot be used."""


class Predictor:
    """Scores documents with the model version named by the caller."""

    def __init__(
        self,
        model: Any,
        *,
        version: str,
        root: Path,
        max_document_characters: int,
    ) -> None:
        self.model = model
        self.version = version
        self.root = root
        self.max_document_characters = max_document_characters

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> Predictor:
        """Load ``AGENTSFER_MODEL_VERSION`` and refuse to guess another version."""

        env = os.environ if environ is None else environ
        config_path = Path(env.get("AGENTSFER_CONFIG", str(_DEFAULT_CONFIG)))
        config = load_config(config_path, env=dict(env))
        root = (
            Path(env["AGENTSFER_REGISTRY_DIRECTORY"])
            if env.get("AGENTSFER_REGISTRY_DIRECTORY")
            else config.registry.directory
        )
        registry = VersionedModelRegistry(config, root=root)
        available = _available_versions(registry)
        version = env.get("AGENTSFER_MODEL_VERSION", "").strip()
        if not version:
            raise PredictorError(
                "Set AGENTSFER_MODEL_VERSION to a saved registry version. "
                f"Available versions: {_format_versions(available)}."
            )
        if not _VERSION_PATTERN.fullmatch(version) or version not in available:
            raise PredictorError(
                f"Model version {version} was not found. "
                f"Available versions: {_format_versions(available)}."
            )
        try:
            metadata = registry.metadata(version)
            model = _load_selected_model(registry, version, metadata, config)
        except (ArtifactNotFoundError, ArtifactIntegrityError, RegistryError) as exc:
            raise PredictorError(str(exc)) from exc
        settings = metadata.get("model_settings", {})
        limit = settings.get("max_characters", _DEFAULT_MAX_CHARACTERS)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            limit = _DEFAULT_MAX_CHARACTERS
        return cls(model, version=version, root=registry.root, max_document_characters=limit)

    def predict(self, text: object) -> Prediction:
        """Validate the document, then return the selected model's prediction."""

        if not isinstance(text, str):
            raise PredictorError("Document text must be a string.")
        if not text.strip():
            raise PredictorError("Enter document text before asking for a label.")
        if len(text) > self.max_document_characters:
            raise PredictorError(
                f"Document text is longer than {self.max_document_characters} characters."
            )
        try:
            return self.model.predict(text)
        except Exception as exc:
            _raise_if_pretrained_error(exc)
            raise

    def describe(self, text: object) -> str:
        """Format a prediction without repeating the submitted document."""

        prediction = self.predict(text)
        lines = [f"Suggested label: {prediction.label}", "Class probabilities:"]
        for label in self.model.classes:
            lines.append(f"{label}: {prediction.scores[label]:.3f}")
        lines.append(
            "A person should review this suggestion. It is not an automatic routing decision."
        )
        return "\n".join(lines)


def _available_versions(registry: VersionedModelRegistry) -> list[str]:
    if not registry.root.is_dir():
        return []
    return sorted(
        path.name
        for path in registry.root.iterdir()
        if path.is_dir() and _VERSION_PATTERN.fullmatch(path.name)
    )


def _format_versions(versions: list[str]) -> str:
    return ", ".join(versions) if versions else "none"


def _load_selected_model(
    registry: VersionedModelRegistry,
    version: str,
    metadata: Mapping[str, Any],
    config: AppConfig,
) -> Any:
    artifact_type = metadata.get("artifact_type")
    model_name = str(metadata.get("model_name", ""))
    if artifact_type in {"huggingface", "huggingface_external"}:
        from agentsfer.models.pretrained import PretrainedModelError, build_adapter

        adapter = build_adapter("lightweight_huggingface", config)
        try:
            if artifact_type == "huggingface_external":
                return registry.load_external_verified(
                    version,
                    adapter.resolve_external_artifact,
                    adapter.deserialize_model,
                )
            return registry.load_verified(version, adapter.deserialize_model)
        except PretrainedModelError as exc:
            raise PredictorError(str(exc)) from exc
    if artifact_type == "classical":
        try:
            classical = importlib.import_module("agentsfer.classical")
        except ImportError as exc:
            raise PredictorError(
                "The classical model adapter is not available, so this version cannot be loaded."
            ) from exc
        factory = getattr(classical, "build_adapter", None)
        if not callable(factory):
            raise PredictorError(
                "The classical model adapter is not available, so this version cannot be loaded."
            )
        return registry.load_verified(version, factory(model_name, config).deserialize_model)
    raise PredictorError(f"Unsupported model artifact type: {artifact_type}.")


def _raise_if_pretrained_error(exc: Exception) -> None:
    if (
        type(exc).__module__ == "agentsfer.models.pretrained"
        and type(exc).__name__ == "PretrainedModelError"
    ):
        raise PredictorError(str(exc)) from exc
