"""Immutable, checksummed local model artifact registry."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, TypeVar

from agentsfer.config import AppConfig
from agentsfer.contracts import validate_metric_value
from agentsfer.tracking import _json_value

_VERSION_PATTERN = re.compile(r"^v(\d{4,})$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_HUB_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
_HUB_REPOSITORY_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
MAX_ARTIFACT_BYTES = 90 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
T = TypeVar("T")


class RegistryError(ValueError):
    """Raised for invalid registration requests or unavailable model artifacts."""


class ArtifactNotFoundError(RegistryError):
    """Raised when a selected model version or artifact is missing."""


class ArtifactIntegrityError(RegistryError):
    """Raised when an artifact is missing, unsafe, or fails its SHA-256 check."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _safe_relative_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise RegistryError(f"Unsafe artifact path: {value!r}")
    path = PurePosixPath(value)
    raw_parts = value.split("/")
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in raw_parts):
        raise RegistryError(f"Unsafe artifact path: {value!r}")
    if path.parts and re.match(r"^[A-Za-z]:", path.parts[0]):
        raise RegistryError(f"Unsafe artifact path: {value!r}")
    return path


def _safe_metadata(value: Mapping[str, Any], field: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise RegistryError(f"{field} must be a string-keyed mapping")
    try:
        safe = _json_value(dict(value), field)
    except ValueError as exc:
        raise RegistryError(f"Unsafe {field}: {exc}") from exc
    if not isinstance(safe, dict):
        raise RegistryError(f"{field} must be a mapping")
    return safe


class VersionedModelRegistry:
    """Register artifacts under sequential immutable version IDs.

    Each version directory contains metadata.json, manifest.json, and artifacts/.
    A bundle may be a single file or a directory-like mapping of relative paths.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        root: str | Path | None = None,
        max_artifact_bytes: int = MAX_ARTIFACT_BYTES,
    ) -> None:
        if not config.registry.save_model_weights:
            raise RegistryError(
                "Artifact registration is disabled; set registry.save_model_weights to true"
            )
        if (
            isinstance(max_artifact_bytes, bool)
            or not isinstance(max_artifact_bytes, int)
            or max_artifact_bytes <= 0
        ):
            raise RegistryError("max_artifact_bytes must be a positive integer")
        self.config = config
        self.root = Path(root if root is not None else config.registry.directory).resolve()
        self.max_artifact_bytes = max_artifact_bytes
        self.root.mkdir(parents=True, exist_ok=True)

    def list_versions(self) -> tuple[str, ...]:
        """Return registered version directory names in ascending order."""

        versions = [
            entry.name
            for entry in self.root.iterdir()
            if entry.is_dir() and _VERSION_PATTERN.fullmatch(entry.name)
        ]
        return tuple(sorted(versions, key=lambda name: int(name[1:])))

    def register(
        self,
        *,
        artifacts: str | Path | Mapping[str, str | Path],
        artifact_type: str,
        model_name: str,
        experiment_id: str,
        model_settings: Mapping[str, Any],
        dataset_fingerprint: str,
        metrics: Mapping[str, float],
        library_versions: Mapping[str, str],
    ) -> str:
        """Copy and atomically register one artifact bundle; never replaces a version."""

        if artifact_type not in {"classical", "huggingface"}:
            raise RegistryError("artifact_type must be 'classical' or 'huggingface'")
        for field, value in (
            ("model_name", model_name),
            ("experiment_id", experiment_id),
            ("dataset_fingerprint", dataset_fingerprint),
        ):
            if not isinstance(value, str) or not value.strip():
                raise RegistryError(f"{field} must be a non-empty string")
        _safe_metadata({"model_name": model_name}, "model metadata")
        try:
            uuid.UUID(experiment_id)
        except ValueError as exc:
            raise RegistryError("experiment_id must be a UUID from a tracked run") from exc
        if not isinstance(dataset_fingerprint, str) or any(
            char.isspace() for char in dataset_fingerprint
        ):
            raise RegistryError(
                "dataset_fingerprint must be a bounded identifier without whitespace"
            )
        if len(dataset_fingerprint) > 256:
            raise RegistryError("dataset_fingerprint must be no longer than 256 characters")
        safe_settings = _safe_metadata(model_settings, "model_settings")
        safe_metrics = _safe_metadata(metrics, "metrics")
        safe_versions = _safe_metadata(library_versions, "library_versions")
        try:
            safe_metrics = {
                name: validate_metric_value(name, value) for name, value in safe_metrics.items()
            }
        except ValueError as exc:
            raise RegistryError(f"Invalid aggregate metric: {exc}") from exc
        if any(not isinstance(value, str) for value in safe_versions.values()):
            raise RegistryError("library_versions values must be strings")
        files = self._normalize_sources(artifacts)

        lock_path = self.root / ".registration.lock"
        try:
            lock_descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise RegistryError("Another registry registration is in progress") from exc
        os.close(lock_descriptor)
        temp_dir: Path | None = None
        try:
            version = self._next_version()
            destination = self.root / version
            temp_dir = self.root / f".{version}.{uuid.uuid4().hex}.tmp"
            artifacts_dir = temp_dir / "artifacts"
            artifacts_dir.mkdir(parents=True)
            manifest_files: dict[str, dict[str, Any]] = {}
            total_bytes = 0
            for relative_path, source in files.items():
                relative = _safe_relative_path(relative_path)
                if source.is_symlink() or not source.is_file():
                    raise RegistryError(
                        f"Artifact source must be a regular non-symlink file: {source}"
                    )
                file_destination = artifacts_dir.joinpath(*relative.parts)
                resolved = file_destination.resolve()
                if not resolved.is_relative_to(artifacts_dir.resolve()):
                    raise RegistryError(f"Artifact path escapes version directory: {relative_path}")
                file_destination.parent.mkdir(parents=True, exist_ok=True)
                size, digest = self._copy_and_hash(
                    source, file_destination, self.max_artifact_bytes - total_bytes
                )
                total_bytes += size
                if total_bytes > self.max_artifact_bytes:
                    raise RegistryError(
                        f"Artifact bundle exceeds {self.max_artifact_bytes} byte repository limit"
                    )
                manifest_files[relative.as_posix()] = {"size_bytes": size, "sha256": digest}
            if not manifest_files:
                raise RegistryError("At least one artifact file is required")

            metadata = {
                "schema_version": 1,
                "version": version,
                "registered_at_utc": _utc_now(),
                "artifact_type": artifact_type,
                "model_name": model_name,
                "experiment_id": experiment_id,
                "model_settings": safe_settings,
                "dataset_revision": self.config.dataset.revision,
                "dataset_fingerprint": dataset_fingerprint,
                "metrics": safe_metrics,
                "library_versions": safe_versions,
            }
            metadata_bytes = (
                json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False) + "\n"
            ).encode("utf-8")
            manifest = {
                "schema_version": 1,
                "algorithm": "sha256",
                "artifact_mode": "local",
                "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
                "total_size_bytes": total_bytes,
                "files": manifest_files,
            }
            (temp_dir / "metadata.json").write_bytes(metadata_bytes)
            (temp_dir / "manifest.json").write_text(
                json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            if destination.exists():
                raise RegistryError(f"Refusing to overwrite existing model version {version}")
            for item in temp_dir.rglob("*"):
                item.chmod(0o444 if item.is_file() else 0o555)
            # macOS refuses to rename a directory that is already read-only.
            os.rename(temp_dir, destination)
            destination.chmod(0o555)
            temp_dir = None
            return version
        finally:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            lock_path.unlink(missing_ok=True)

    def register_external_huggingface(
        self,
        *,
        repo_id: str,
        revision: str,
        files: Mapping[str, Mapping[str, Any]],
        model_name: str,
        experiment_id: str,
        model_settings: Mapping[str, Any],
        dataset_fingerprint: str,
        metrics: Mapping[str, float],
        library_versions: Mapping[str, str],
    ) -> str:
        """Register an immutable Hub reference and expected per-file SHA-256 digests.

        Model bytes remain in the Hub/cache and are not copied into this repository.
        ``files`` maps safe Hub-relative paths to ``sha256`` and ``size_bytes`` metadata.
        Integrity is checked against resolved files before external deserialization.
        """

        if not isinstance(repo_id, str) or not _HUB_REPOSITORY_PATTERN.fullmatch(repo_id):
            raise RegistryError("repo_id must use the Hugging Face owner/name format")
        if not isinstance(revision, str) or not _HUB_REVISION_PATTERN.fullmatch(revision):
            raise RegistryError("revision must be a pinned 40-character Hub commit hash")
        if not isinstance(files, Mapping) or not files:
            raise RegistryError("External model files must include path, SHA-256, and size entries")
        expected_files: dict[str, dict[str, Any]] = {}
        for name, details in files.items():
            safe_name = _safe_relative_path(name).as_posix()
            if not isinstance(details, Mapping):
                raise RegistryError(f"External file metadata must be a mapping: {safe_name}")
            digest = details.get("sha256")
            size = details.get("size_bytes")
            if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
                raise RegistryError(f"External file requires a lowercase SHA-256: {safe_name}")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise RegistryError(
                    f"External file size must be a non-negative integer: {safe_name}"
                )
            expected_files[safe_name] = {"sha256": digest, "size_bytes": size}
        for field, value in (
            ("model_name", model_name),
            ("experiment_id", experiment_id),
            ("dataset_fingerprint", dataset_fingerprint),
        ):
            if not isinstance(value, str) or not value.strip():
                raise RegistryError(f"{field} must be a non-empty string")
        _safe_metadata({"model_name": model_name}, "model metadata")
        try:
            uuid.UUID(experiment_id)
        except ValueError as exc:
            raise RegistryError("experiment_id must be a UUID from a tracked run") from exc
        if len(dataset_fingerprint) > 256 or any(char.isspace() for char in dataset_fingerprint):
            raise RegistryError("dataset_fingerprint must be a bounded identifier")
        safe_settings = _safe_metadata(model_settings, "model_settings")
        safe_metrics = _safe_metadata(metrics, "metrics")
        try:
            safe_metrics = {
                name: validate_metric_value(name, value) for name, value in safe_metrics.items()
            }
        except ValueError as exc:
            raise RegistryError(f"Invalid aggregate metric: {exc}") from exc
        safe_versions = _safe_metadata(library_versions, "library_versions")
        if any(not isinstance(value, str) for value in safe_versions.values()):
            raise RegistryError("library_versions values must be strings")

        external_reference = {
            "schema_version": 1,
            "source": "huggingface_hub",
            "repo_id": repo_id,
            "revision": revision,
            "total_size_bytes": sum(entry["size_bytes"] for entry in expected_files.values()),
            "files": expected_files,
        }
        reference_bytes = (
            json.dumps(external_reference, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8")

        lock_path = self.root / ".registration.lock"
        try:
            lock_descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise RegistryError("Another registry registration is in progress") from exc
        os.close(lock_descriptor)
        temp_dir: Path | None = None
        try:
            version = self._next_version()
            destination = self.root / version
            temp_dir = self.root / f".{version}.{uuid.uuid4().hex}.tmp"
            temp_dir.mkdir()
            (temp_dir / "external_reference.json").write_bytes(reference_bytes)
            metadata = {
                "schema_version": 1,
                "version": version,
                "registered_at_utc": _utc_now(),
                "artifact_type": "huggingface_external",
                "model_name": model_name,
                "experiment_id": experiment_id,
                "model_settings": safe_settings,
                "dataset_revision": self.config.dataset.revision,
                "dataset_fingerprint": dataset_fingerprint,
                "metrics": safe_metrics,
                "library_versions": safe_versions,
                "external_model": {"repo_id": repo_id, "revision": revision},
            }
            metadata_bytes = (
                json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False) + "\n"
            ).encode("utf-8")
            (temp_dir / "metadata.json").write_bytes(metadata_bytes)
            manifest = {
                "schema_version": 1,
                "algorithm": "sha256",
                "artifact_mode": "external_huggingface",
                "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
                "external_reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
                "total_size_bytes": 0,
                "files": {},
            }
            (temp_dir / "manifest.json").write_text(
                json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            if destination.exists():
                raise RegistryError(f"Refusing to overwrite existing model version {version}")
            for item in temp_dir.rglob("*"):
                item.chmod(0o444 if item.is_file() else 0o555)
            # macOS refuses to rename a directory that is already read-only.
            os.rename(temp_dir, destination)
            destination.chmod(0o555)
            temp_dir = None
            return version
        finally:
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            lock_path.unlink(missing_ok=True)

    def metadata(self, version: str) -> dict[str, Any]:
        """Return metadata for an explicitly selected registered version."""

        version_dir = self._version_directory(version)
        path = version_dir / "metadata.json"
        if not path.is_file():
            raise ArtifactNotFoundError(f"Metadata is missing for model version {version}")
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactIntegrityError(
                f"Metadata is corrupted for model version {version}"
            ) from exc
        if not isinstance(metadata, dict):
            raise ArtifactIntegrityError(f"Metadata is not an object for model version {version}")
        if metadata.get("version") != version:
            raise ArtifactIntegrityError(f"Metadata version does not match {version}")
        manifest_path = version_dir / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactIntegrityError(
                f"Manifest is unreadable for model version {version}"
            ) from exc
        if not isinstance(manifest, dict):
            raise ArtifactIntegrityError(f"Manifest is not an object for model version {version}")
        expected_digest = manifest.get("metadata_sha256")
        if not isinstance(expected_digest, str) or not _SHA256_PATTERN.fullmatch(expected_digest):
            raise ArtifactIntegrityError(
                f"Metadata checksum is invalid for model version {version}"
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_digest:
            raise ArtifactIntegrityError(
                f"Metadata integrity check failed for model version {version}"
            )
        return metadata

    def verify(self, version: str) -> dict[str, Path]:
        """Verify every artifact and return the relative-path to local-path mapping."""

        version_dir = self._version_directory(version)
        manifest_path = version_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactNotFoundError(f"Manifest is missing for model version {version}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactIntegrityError(
                f"Manifest is corrupted for model version {version}"
            ) from exc
        if not isinstance(manifest, dict):
            raise ArtifactIntegrityError(f"Manifest is not an object for model version {version}")
        if manifest.get("algorithm") != "sha256" or not isinstance(manifest.get("files"), dict):
            raise ArtifactIntegrityError(f"Invalid artifact manifest for model version {version}")
        metadata_path = version_dir / "metadata.json"
        metadata_digest = manifest.get("metadata_sha256")
        if not metadata_path.is_file() or not isinstance(metadata_digest, str):
            raise ArtifactNotFoundError(f"Metadata is missing for model version {version}")
        if not _SHA256_PATTERN.fullmatch(metadata_digest):
            raise ArtifactIntegrityError(f"Invalid metadata checksum for model version {version}")
        if hashlib.sha256(metadata_path.read_bytes()).hexdigest() != metadata_digest:
            raise ArtifactIntegrityError(
                f"Metadata integrity check failed for model version {version}"
            )
        artifact_mode = manifest.get("artifact_mode", "local")
        if artifact_mode == "external_huggingface":
            if manifest.get("files") != {} or manifest.get("total_size_bytes") != 0:
                raise ArtifactIntegrityError(
                    "External registry manifest must not claim local artifacts"
                )
            reference_path = version_dir / "external_reference.json"
            reference_digest = manifest.get("external_reference_sha256")
            if not reference_path.is_file() or not isinstance(reference_digest, str):
                raise ArtifactNotFoundError(f"External reference is missing for {version}")
            if not _SHA256_PATTERN.fullmatch(reference_digest):
                raise ArtifactIntegrityError(
                    f"External reference checksum is invalid for {version}"
                )
            if hashlib.sha256(reference_path.read_bytes()).hexdigest() != reference_digest:
                raise ArtifactIntegrityError(
                    f"External reference integrity check failed for {version}"
                )
            try:
                reference = json.loads(reference_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ArtifactIntegrityError(
                    f"External reference is corrupted for {version}"
                ) from exc
            self._validate_external_reference(reference)
            version_metadata = self.metadata(version)
            if version_metadata.get(
                "artifact_type"
            ) != "huggingface_external" or version_metadata.get("external_model") != {
                "repo_id": reference["repo_id"],
                "revision": reference["revision"],
            }:
                raise ArtifactIntegrityError(
                    f"External reference does not match metadata for {version}"
                )
            return {}
        if artifact_mode != "local":
            raise ArtifactIntegrityError(f"Unsupported artifact mode for model version {version}")
        artifact_root = version_dir / "artifacts"
        verified: dict[str, Path] = {}
        total_size = 0
        for relative_text, details in manifest["files"].items():
            relative = _safe_relative_path(relative_text)
            if not isinstance(details, dict) or not _SHA256_PATTERN.fullmatch(
                str(details.get("sha256", ""))
            ):
                raise ArtifactIntegrityError(f"Invalid checksum entry for {relative_text!r}")
            artifact_path = artifact_root.joinpath(*relative.parts)
            if not artifact_path.is_file() or self._has_symlink_component(
                artifact_root, artifact_path
            ):
                raise ArtifactNotFoundError(
                    f"Artifact is missing or unsafe: {version}/{relative_text}"
                )
            if not artifact_path.resolve().is_relative_to(artifact_root.resolve()):
                raise ArtifactIntegrityError(
                    f"Artifact path escapes version directory: {relative_text}"
                )
            size, digest = self._hash_file(artifact_path)
            if size != details.get("size_bytes") or digest != details["sha256"]:
                raise ArtifactIntegrityError(
                    f"Artifact integrity check failed: {version}/{relative_text}"
                )
            total_size += size
            verified[relative.as_posix()] = artifact_path
        if not verified or total_size != manifest.get("total_size_bytes"):
            raise ArtifactIntegrityError(
                f"Artifact bundle size mismatch for model version {version}"
            )
        if total_size > self.max_artifact_bytes:
            raise ArtifactIntegrityError(
                f"Artifact bundle exceeds configured size limit for {version}"
            )
        return verified

    def load_verified(self, version: str, deserializer: Callable[[Path], T]) -> T:
        """Verify the entire bundle before invoking a model deserializer.

        A single-file bundle passes its file path. Multi-file Hugging Face bundles pass
        the artifacts directory so ``from_pretrained`` can resolve the local files.
        """

        verified = self.verify(version)
        version_dir = self._version_directory(version)
        if not verified and self.metadata(version).get("artifact_type") == "huggingface_external":
            raise RegistryError("External models require load_external_verified()")
        if len(verified) == 1:
            artifact = next(iter(verified.values()))
        else:
            artifact = version_dir / "artifacts"
        return deserializer(artifact)

    def load_external_verified(
        self,
        version: str,
        resolver: Callable[[str, str, tuple[str, ...]], str | Path],
        deserializer: Callable[[Path], T],
    ) -> T:
        """Resolve a pinned Hub snapshot, verify every file, then deserialize it.

        ``resolver`` receives ``repo_id``, immutable commit ``revision``, and the exact
        expected relative filenames. A typical implementation calls
        ``snapshot_download(repo_id, revision=revision, allow_patterns=list(files))``.
        External bytes are never copied into the registry or limited by its 90 MiB local
        bundle cap; expected SHA-256 values and sizes are checked before the callback.
        """

        self.verify(version)
        version_dir = self._version_directory(version)
        metadata = self.metadata(version)
        if metadata.get("artifact_type") != "huggingface_external":
            raise RegistryError(f"{version} is not an external Hugging Face model")
        reference = json.loads(
            (version_dir / "external_reference.json").read_text(encoding="utf-8")
        )
        expected_files = reference["files"]
        try:
            resolved_root = Path(
                resolver(reference["repo_id"], reference["revision"], tuple(expected_files))
            )
        except Exception as exc:
            raise ArtifactNotFoundError(
                "Could not resolve the pinned external model snapshot"
            ) from exc
        if not resolved_root.is_dir():
            raise ArtifactNotFoundError("External model resolver did not return a directory")
        for relative_text, expected in expected_files.items():
            relative = _safe_relative_path(relative_text)
            artifact_path = resolved_root.joinpath(*relative.parts)
            if not artifact_path.is_file():
                raise ArtifactNotFoundError(f"External model file is missing: {relative_text}")
            size, digest = self._hash_file(artifact_path)
            if size != expected["size_bytes"] or digest != expected["sha256"]:
                raise ArtifactIntegrityError(
                    f"External model file integrity check failed: {relative_text}"
                )
        return deserializer(resolved_root)

    @staticmethod
    def _validate_external_reference(reference: Any) -> None:
        if not isinstance(reference, dict):
            raise ArtifactIntegrityError("External model reference must be a JSON object")
        if reference.get("source") != "huggingface_hub":
            raise ArtifactIntegrityError("External model source is unsupported")
        if not isinstance(reference.get("repo_id"), str) or not _HUB_REPOSITORY_PATTERN.fullmatch(
            reference["repo_id"]
        ):
            raise ArtifactIntegrityError("External model repository identifier is invalid")
        if not isinstance(reference.get("revision"), str) or not _HUB_REVISION_PATTERN.fullmatch(
            reference["revision"]
        ):
            raise ArtifactIntegrityError("External model revision is not an immutable commit hash")
        files = reference.get("files")
        if not isinstance(files, dict) or not files:
            raise ArtifactIntegrityError("External model reference has no files")
        total = 0
        for relative_text, details in files.items():
            _safe_relative_path(relative_text)
            if not isinstance(details, dict) or not _SHA256_PATTERN.fullmatch(
                str(details.get("sha256", ""))
            ):
                raise ArtifactIntegrityError(f"Invalid external file checksum: {relative_text}")
            size = details.get("size_bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise ArtifactIntegrityError(f"Invalid external file size: {relative_text}")
            total += size
        if reference.get("total_size_bytes") != total:
            raise ArtifactIntegrityError(
                "External model bundle size does not match its file manifest"
            )

    def _normalize_sources(
        self, artifacts: str | Path | Mapping[str, str | Path]
    ) -> dict[str, Path]:
        if isinstance(artifacts, (str, Path)):
            source = Path(artifacts)
            if source.is_symlink():
                raise RegistryError("Artifact sources may not be symlinks")
            if source.is_dir():
                files = {
                    path.relative_to(source).as_posix(): path
                    for path in source.rglob("*")
                    if path.is_file()
                }
                if any(path.is_symlink() for path in source.rglob("*")):
                    raise RegistryError("Artifact directories may not contain symlinks")
                if not files:
                    raise RegistryError("Artifact directory is empty")
                return files
            return {source.name: source}
        if not isinstance(artifacts, Mapping) or not artifacts:
            raise RegistryError("artifacts must be a file, directory, or non-empty path mapping")
        result: dict[str, Path] = {}
        for name, source in artifacts.items():
            _safe_relative_path(name)
            result[name] = Path(source)
        return result

    def _next_version(self) -> str:
        existing = [
            int(match.group(1))
            for entry in self.root.iterdir()
            if (match := _VERSION_PATTERN.fullmatch(entry.name))
        ]
        return f"v{max(existing, default=0) + 1:04d}"

    def _version_directory(self, version: str) -> Path:
        if not isinstance(version, str) or not _VERSION_PATTERN.fullmatch(version):
            raise RegistryError("Select an explicit version such as 'v0001'")
        path = self.root / version
        if path.is_symlink() or not path.is_dir():
            raise ArtifactNotFoundError(f"Model version does not exist: {version}")
        return path

    @staticmethod
    def _copy_and_hash(source: Path, destination: Path, remaining_bytes: int) -> tuple[int, str]:
        if remaining_bytes <= 0:
            raise RegistryError("Artifact bundle exceeds repository size limit")
        digest = hashlib.sha256()
        copied = 0
        try:
            with source.open("rb") as input_stream, destination.open("xb") as output_stream:
                while chunk := input_stream.read(_CHUNK_BYTES):
                    copied += len(chunk)
                    if copied > remaining_bytes:
                        raise RegistryError("Artifact bundle exceeds repository size limit")
                    digest.update(chunk)
                    output_stream.write(chunk)
        except OSError as exc:
            raise RegistryError(f"Could not copy artifact {source.name}") from exc
        return copied, digest.hexdigest()

    @staticmethod
    def _hash_file(path: Path) -> tuple[int, str]:
        digest = hashlib.sha256()
        size = 0
        try:
            with path.open("rb") as stream:
                while chunk := stream.read(_CHUNK_BYTES):
                    size += len(chunk)
                    digest.update(chunk)
        except OSError as exc:
            raise ArtifactNotFoundError(f"Cannot read artifact: {path.name}") from exc
        return size, digest.hexdigest()

    @staticmethod
    def _has_symlink_component(root: Path, target: Path) -> bool:
        current = target
        while current != root and current != current.parent:
            if current.is_symlink():
                return True
            current = current.parent
        return root.is_symlink()
