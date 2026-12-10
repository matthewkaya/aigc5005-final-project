"""Version sequencing, artifact integrity, and safe loading tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from agentsfer.config import load_config
from agentsfer.registry import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    RegistryError,
    VersionedModelRegistry,
)


@pytest.fixture
def registry(tmp_path: Path) -> VersionedModelRegistry:
    return VersionedModelRegistry(load_config(env={}), root=tmp_path / "registry")


def _register(registry: VersionedModelRegistry, artifact: Path, *, kind: str = "classical") -> str:
    return registry.register(
        artifacts=artifact,
        artifact_type=kind,
        model_name="tfidf_linear_svm",
        experiment_id="00000000-0000-4000-8000-000000000042",
        model_settings={"C": 1.0, "ngram_range": [1, 2]},
        dataset_fingerprint="sha256:dataset-0123456789",
        metrics={"macro_f1": 0.86, "accuracy": 0.87},
        library_versions={"scikit-learn": "1.10.0"},
    )


def _artifact(
    tmp_path: Path, name: str = "pipeline.joblib", content: bytes = b"model-bytes"
) -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_registers_single_file_classical_artifact_with_integrity_metadata(
    registry: VersionedModelRegistry, tmp_path: Path
) -> None:
    source = _artifact(tmp_path)
    version = _register(registry, source)

    assert version == "v0001"
    metadata = registry.metadata(version)
    manifest = json.loads((registry.root / version / "manifest.json").read_text())
    assert metadata["experiment_id"] == "00000000-0000-4000-8000-000000000042"
    assert metadata["dataset_fingerprint"] == "sha256:dataset-0123456789"
    assert metadata["metrics"]["macro_f1"] == 0.86
    assert metadata["library_versions"]["scikit-learn"] == "1.10.0"
    assert (
        manifest["files"]["pipeline.joblib"]["sha256"] == hashlib.sha256(b"model-bytes").hexdigest()
    )
    assert "pipeline.joblib" in registry.verify(version)


def test_registers_multi_file_huggingface_bundle_and_loads_selected_version(
    registry: VersionedModelRegistry, tmp_path: Path
) -> None:
    source_dir = tmp_path / "hf"
    (source_dir / "tokenizer").mkdir(parents=True)
    (source_dir / "config.json").write_text('{"model_type":"bert"}', encoding="utf-8")
    (source_dir / "tokenizer" / "vocab.txt").write_text("hello\nworld", encoding="utf-8")
    version = registry.register(
        artifacts=source_dir,
        artifact_type="huggingface",
        model_name="distilbert-base-uncased",
        experiment_id="00000000-0000-4000-8000-000000000073",
        model_settings={"max_length": 256},
        dataset_fingerprint="sha256:dataset-abcdef",
        metrics={"macro_f1": 0.88},
        library_versions={"transformers": "5.27.0"},
    )

    selected_path = registry.load_verified(version, lambda path: path)
    assert version == "v0001"
    assert selected_path.is_dir()
    assert (selected_path / "config.json").is_file()
    assert (selected_path / "tokenizer" / "vocab.txt").is_file()
    assert registry.metadata(version)["artifact_type"] == "huggingface"


def test_versions_are_sequential_immutable_and_explicit(
    registry: VersionedModelRegistry, tmp_path: Path
) -> None:
    first = _register(registry, _artifact(tmp_path, "first.joblib"))
    second = _register(registry, _artifact(tmp_path, "second.joblib"))

    assert (first, second) == ("v0001", "v0002")
    assert registry.list_versions() == ("v0001", "v0002")
    with pytest.raises(RegistryError, match="explicit version"):
        registry.verify("latest")
    with pytest.raises(ArtifactNotFoundError, match="does not exist"):
        registry.verify("v9999")


@pytest.mark.parametrize(
    "unsafe_path",
    ["../escape.bin", "/absolute.bin", "a/../../escape", "C:/escape.bin", "a\\b.bin", "."],
)
def test_rejects_unsafe_artifact_paths(
    registry: VersionedModelRegistry, tmp_path: Path, unsafe_path: str
) -> None:
    source = _artifact(tmp_path)
    with pytest.raises(RegistryError, match="Unsafe artifact path"):
        registry.register(
            artifacts={unsafe_path: source},
            artifact_type="classical",
            model_name="classifier",
            experiment_id="00000000-0000-4000-8000-000000000001",
            model_settings={},
            dataset_fingerprint="dataset-hash",
            metrics={"macro_f1": 0.5},
            library_versions={},
        )


@pytest.mark.parametrize("artifact_type", ["torchscript", "pickle", ""])
def test_rejects_unsupported_artifact_type(
    registry: VersionedModelRegistry, tmp_path: Path, artifact_type: str
) -> None:
    with pytest.raises(RegistryError, match="artifact_type"):
        _register(registry, _artifact(tmp_path), kind=artifact_type)


def test_rejects_oversized_artifact_without_publishing_partial_version(
    tmp_path: Path,
) -> None:
    small_registry = VersionedModelRegistry(
        load_config(env={}), root=tmp_path / "registry", max_artifact_bytes=5
    )
    with pytest.raises(RegistryError, match="size limit"):
        _register(small_registry, _artifact(tmp_path, content=b"sixsix"))
    assert small_registry.list_versions() == ()
    assert not (small_registry.root / ".registration.lock").exists()
    assert not list(small_registry.root.glob("*.tmp"))


def test_missing_and_corrupted_artifacts_raise_clear_errors(
    registry: VersionedModelRegistry, tmp_path: Path
) -> None:
    version = _register(registry, _artifact(tmp_path))
    stored_artifact = registry.root / version / "artifacts" / "pipeline.joblib"
    stored_artifact.chmod(0o644)
    stored_artifact.write_bytes(b"tampered")
    with pytest.raises(ArtifactIntegrityError, match="integrity check failed"):
        registry.verify(version)
    stored_artifact.parent.chmod(0o755)
    stored_artifact.unlink()
    with pytest.raises(ArtifactNotFoundError, match="missing or unsafe"):
        registry.verify(version)


def test_verifies_all_artifacts_before_deserializer_is_called(
    registry: VersionedModelRegistry, tmp_path: Path
) -> None:
    version = _register(registry, _artifact(tmp_path))
    stored_artifact = registry.root / version / "artifacts" / "pipeline.joblib"
    stored_artifact.chmod(0o644)
    stored_artifact.write_bytes(b"corrupt")
    called = False

    def deserialize(path: Path) -> object:
        nonlocal called
        called = True
        return path

    with pytest.raises(ArtifactIntegrityError):
        registry.load_verified(version, deserialize)
    assert called is False


def test_rejects_source_symlinks(registry: VersionedModelRegistry, tmp_path: Path) -> None:
    source = _artifact(tmp_path)
    symlink = tmp_path / "alias.bin"
    symlink.symlink_to(source)
    with pytest.raises(RegistryError, match="symlinks"):
        _register(registry, symlink)


def test_artifact_size_limit_argument_must_be_positive(tmp_path: Path) -> None:
    with pytest.raises(RegistryError, match="positive integer"):
        VersionedModelRegistry(load_config(env={}), root=tmp_path / "r", max_artifact_bytes=0)


def test_registry_respects_configuration_storage_policy(tmp_path: Path) -> None:
    from dataclasses import replace

    config = load_config(env={})
    disabled = replace(config, registry=replace(config.registry, save_model_weights=False))
    with pytest.raises(RegistryError, match="disabled"):
        VersionedModelRegistry(disabled, root=tmp_path / "r")


def test_registered_files_are_read_only(registry: VersionedModelRegistry, tmp_path: Path) -> None:
    version = _register(registry, _artifact(tmp_path))
    stored = registry.root / version / "artifacts" / "pipeline.joblib"
    assert stored.stat().st_mode & 0o222 == 0
