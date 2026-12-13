"""Reproducible data acquisition and sampling for Agentsfer."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from agentsfer.contracts import DatasetSplit, DataSplit, DocumentRecord

# ============================================================
# Pinned dataset acquisition settings
# ============================================================

DATASET_ID = "AyoubChLin/Company-document-dataset-v2"

DATASET_REVISION = "0e9f5198e7e09f858834e544f96ec12436fdbb5e"

DOCUMENT_LABELS = (
    "credit_note",
    "invoice",
    "packing_slip",
    "purchase_order",
    "quote",
    "receipt",
    "shipping_order",
    "work_order",
)

REVISED_SEVEN_CATEGORY_LABELS = tuple(label for label in DOCUMENT_LABELS if label != "work_order")

PROJECTED_COLUMNS = (
    "doc_id",
    "split",
    "document_type",
    "locale",
    "company",
    "source",
    "variant",
    "layout",
    "theme",
    "file_content",
)


# ============================================================
# Deterministic document sampling
# ============================================================


def sample_documents(
    records: Iterable[DocumentRecord],
    split: DataSplit,
    label: str,
    quota: int,
    seed: int,
) -> DatasetSplit:
    """Select English documents deterministically from an official split."""

    if quota <= 0:
        raise ValueError("Sampling quota must be positive")

    eligible = []
    seen_ids = set()

    for record in records:
        if record.split != split:
            raise ValueError("Unexpected document split")

        if record.document_type != label:
            raise ValueError("Document label mismatch")

        if record.locale != "en":
            continue

        if record.doc_id in seen_ids:
            raise ValueError("Duplicate document ID detected")

        seen_ids.add(record.doc_id)
        eligible.append(record)

    if len(eligible) < quota:
        raise ValueError(
            f"Insufficient English documents for {label}: "
            f"required={quota}, available={len(eligible)}"
        )

    def sampling_key(record: DocumentRecord) -> tuple[str, str]:
        value = f"{seed}:{record.doc_id}".encode()
        digest = hashlib.sha256(value).hexdigest()
        return digest, record.doc_id

    selected = sorted(eligible, key=sampling_key)[:quota]

    return DatasetSplit(
        name=split,
        records=tuple(selected),
    )


# ============================================================
# Pinned Parquet shard discovery
# ============================================================


def list_parquet_shards(
    label: str,
    split: DataSplit,
) -> tuple[str, ...]:
    """Identify Parquet shards at the pinned dataset revision."""
    from huggingface_hub import HfApi

    if label not in DOCUMENT_LABELS:
        raise ValueError(f"Unsupported document label: {label}")

    split = DataSplit(split)

    files = retry_operation(
        lambda: HfApi().list_repo_files(
            repo_id=DATASET_ID,
            repo_type="dataset",
            revision=DATASET_REVISION,
        )
    )

    prefix = f"data/{label}/{split.value}-"

    shards = tuple(
        sorted(path for path in files if path.startswith(prefix) and path.endswith(".parquet"))
    )

    if not shards:
        raise ValueError(f"No Parquet shards found for {label}/{split.value}")

    return shards


# ============================================================
# Dataset schema inspection
# ============================================================


def inspect_parquet_schema(
    label: str,
    split: DataSplit,
) -> dict[str, str]:
    """Inspect a remote Parquet schema without reading document rows."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    split = DataSplit(split)

    if split == DataSplit.TEST:
        raise ValueError("Test inspection is deferred until final evaluation")

    shards = list_parquet_shards(label, split)

    fs = HfFileSystem()

    path = f"datasets/{DATASET_ID}@{DATASET_REVISION}/{shards[0]}"

    with fs.open(path, "rb") as remote_file:
        parquet = pq.ParquetFile(remote_file)
        schema = parquet.schema_arrow

        missing = set(PROJECTED_COLUMNS) - set(schema.names)

        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        return {field.name: str(field.type) for field in schema}


# ============================================================
# Controlled projected data reader
# ============================================================


def read_projected_rows(
    label: str,
    split: DataSplit,
    *,
    allow_test: bool = False,
):
    """Read English documents from revision-specific cached shards."""
    import pyarrow.parquet as pq

    split = DataSplit(split)

    if split == DataSplit.TEST and not allow_test:
        raise ValueError("Test acquisition is deferred until final evaluation")

    shards = list_parquet_shards(label, split)

    for shard in shards:
        if split == DataSplit.TEST:
            cache_file = cache_projected_shard(
                shard,
                allow_test=True,
            )
        else:
            cache_file = cache_projected_shard(shard)

        parquet = pq.ParquetFile(cache_file)

        for batch in parquet.iter_batches(
            batch_size=512,
            columns=list(PROJECTED_COLUMNS),
        ):
            for row in batch.to_pylist():
                if row["document_type"] != label:
                    raise ValueError("Document label mismatch")

                if row["split"] != split.value:
                    raise ValueError("Document split mismatch")

                if row["locale"] == "en":
                    yield row


# ============================================================
# Network retry and bounded backoff
# ============================================================


def retry_operation(
    operation,
    max_attempts=4,
    base_delay=2.0,
):
    """Retry temporary network failures with bounded backoff."""
    import time

    import httpx

    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")

    if base_delay < 0:
        raise ValueError("base_delay cannot be negative")

    retryable_statuses = {
        408,
        429,
        500,
        502,
        503,
        504,
    }

    for attempt in range(max_attempts):
        try:
            return operation()

        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in retryable_statuses:
                raise

            if attempt == max_attempts - 1:
                raise

        except (
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
        ):
            if attempt == max_attempts - 1:
                raise

        delay = min(
            base_delay * (2**attempt),
            60.0,
        )

        time.sleep(delay)


# ============================================================
# External dataset cache
# ============================================================


def get_dataset_cache_dir():
    """Create a revision-specific cache outside the repository."""
    import os
    from pathlib import Path

    default_cache = Path.home() / ".cache" / "agentsfer" / "datasets"

    cache_root = (
        Path(
            os.environ.get(
                "AGENTSFER_DATA_CACHE",
                str(default_cache),
            )
        )
        .expanduser()
        .resolve()
    )

    repository_root = Path(__file__).resolve().parents[1]

    if cache_root == repository_root or repository_root in cache_root.parents:
        raise ValueError("Dataset cache must be outside the Git repository")

    cache_dir = cache_root / DATASET_REVISION

    cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return cache_dir


def cache_projected_shard(
    shard: str,
    *,
    allow_test: bool = False,
):
    """Cache selected Parquet columns outside the repository."""
    import tempfile
    from pathlib import Path

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    if not shard.startswith("data/") or not shard.endswith(".parquet"):
        raise ValueError("Invalid dataset shard")

    if Path(shard).name.startswith("test-") and not allow_test:
        raise ValueError("Test acquisition is deferred")

    cache_dir = get_dataset_cache_dir()

    cache_key = hashlib.sha256(shard.encode()).hexdigest()

    cache_file = cache_dir / f"{cache_key}.parquet"

    if cache_file.exists():
        schema = pq.read_schema(cache_file)

        if schema.names == list(PROJECTED_COLUMNS):
            return cache_file

        cache_file.unlink()

    def acquire():
        fs = HfFileSystem()

        remote_path = f"datasets/{DATASET_ID}@{DATASET_REVISION}/{shard}"

        with tempfile.NamedTemporaryFile(
            dir=cache_dir,
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)

        try:
            with fs.open(remote_path, "rb") as remote_file:
                parquet = pq.ParquetFile(remote_file)

                schema = parquet.schema_arrow

                for column in PROJECTED_COLUMNS:
                    if column not in schema.names or str(schema.field(column).type) != "string":
                        raise ValueError(f"Invalid required column: {column}")

                projected_schema = (
                    schema.empty_table().select(list(PROJECTED_COLUMNS)).schema.remove_metadata()
                )

                with pq.ParquetWriter(
                    temporary_path,
                    projected_schema,
                    compression="zstd",
                ) as writer:
                    for batch in parquet.iter_batches(
                        batch_size=512,
                        columns=list(PROJECTED_COLUMNS),
                    ):
                        writer.write_batch(batch.replace_schema_metadata(None))

            temporary_path.replace(cache_file)

            return cache_file

        finally:
            temporary_path.unlink(missing_ok=True)

    return retry_operation(acquire)


# ============================================================
# DocumentRecord conversion and validation
# ============================================================


def row_to_document_record(row: dict) -> DocumentRecord:
    """Convert a projected dataset row into a validated document record."""

    required_fields = (
        "doc_id",
        "split",
        "document_type",
        "locale",
        "company",
        "source",
        "file_content",
    )

    for field in required_fields:
        value = row.get(field)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing or invalid required field: {field}")

    if row["document_type"] not in DOCUMENT_LABELS:
        raise ValueError("Unsupported document label")

    if row["locale"] != "en":
        raise ValueError("Only English documents are supported")

    variant = row.get("variant")

    if variant is not None and not isinstance(variant, str):
        raise ValueError("Invalid document variant")

    return DocumentRecord(
        doc_id=row["doc_id"],
        split=DataSplit(row["split"]),
        document_type=row["document_type"],
        locale=row["locale"],
        company=row["company"],
        source=row["source"],
        file_content=row["file_content"],
        variant=variant,
    )


# ============================================================
# Dataset sampling policy
# ============================================================

TRAIN_QUOTA = 750
VALIDATION_QUOTA = 150
TEST_QUOTA = 100

DEFAULT_SAMPLING_SEED = 42
SAMPLING_POLICY_VERSION = "sha256_seed_doc_id_v1"


def build_sampled_split(
    split: DataSplit,
    quota: int,
    seed: int = DEFAULT_SAMPLING_SEED,
    *,
    allow_test: bool = False,
) -> DatasetSplit:
    """Construct a balanced English dataset partition."""

    split = DataSplit(split)

    if split == DataSplit.TEST and not allow_test:
        raise ValueError("Test acquisition is deferred until final evaluation")

    if quota <= 0:
        raise ValueError("Sampling quota must be positive")

    selected_records = []

    for label in DOCUMENT_LABELS:
        if split == DataSplit.TEST:
            rows = read_projected_rows(
                label,
                split,
                allow_test=True,
            )
        else:
            rows = read_projected_rows(label, split)

        records = (row_to_document_record(row) for row in rows)

        sampled = sample_documents(
            records=records,
            split=split,
            label=label,
            quota=quota,
            seed=seed,
        )

        selected_records.extend(sampled.records)

    expected_count = len(DOCUMENT_LABELS) * quota

    if len(selected_records) != expected_count:
        raise ValueError("Unexpected sampled dataset size")

    return DatasetSplit(
        name=split,
        records=tuple(selected_records),
    )


def build_revised_seven_category_test(config, data, sampling_seed: int) -> DatasetSplit:
    """Acquire the separately identified English test subset for seven covered labels."""

    settings = config.dataset
    if tuple(settings.categories) != DOCUMENT_LABELS:
        raise ValueError("The trained classifier configuration must retain all eight labels")
    if settings.target_rows_per_category[DataSplit.TEST] != TEST_QUOTA:
        raise ValueError("The revised protocol requires the pinned 100-row test quota")
    if (
        config.project.random_seed != DEFAULT_SAMPLING_SEED
        or sampling_seed != DEFAULT_SAMPLING_SEED
    ):
        raise ValueError("The revised protocol requires the pinned sampling seed")
    if settings.language_column != "locale" or settings.language_value != "en":
        raise ValueError("The revised protocol requires the pinned English filter")
    if not settings.preserve_official_issuer_splits:
        raise ValueError("Official issuer splits must be preserved")

    selected_records = []
    for label in REVISED_SEVEN_CATEGORY_LABELS:
        rows = read_projected_rows(label, DataSplit.TEST, allow_test=True)
        sampled = sample_documents(
            (row_to_document_record(row) for row in rows),
            DataSplit.TEST,
            label,
            TEST_QUOTA,
            sampling_seed,
        )
        selected_records.extend(sampled.records)

    test = DatasetSplit(name=DataSplit.TEST, records=tuple(selected_records))
    if len(test.records) != len(REVISED_SEVEN_CATEGORY_LABELS) * TEST_QUOTA:
        raise ValueError("Revised held-out sample must contain exactly 700 documents")

    test_ids = [record.doc_id for record in test.records]
    if len(set(test_ids)) != len(test_ids):
        raise ValueError("Duplicate document IDs detected across held-out categories")
    test_issuers = {record.company.strip().casefold() for record in test.records}
    if data.development_issuers & test_issuers:
        raise ValueError("Issuer overlap detected in revised held-out test data")
    if data.development_document_ids & set(test_ids):
        raise ValueError("Document ID overlap detected in revised held-out test data")
    validate_text_leakage(data.train, data.validation, test)
    return test


# ============================================================
# Reproducible dataset fingerprint
# ============================================================


def compute_dataset_fingerprint(
    train: DatasetSplit,
    validation: DatasetSplit,
    sampling_seed: int,
    test_quota: int = TEST_QUOTA,
) -> str:
    """Generate a stable fingerprint without accessing test records."""
    import json

    if train.name != DataSplit.TRAIN:
        raise ValueError("Expected official training split")

    if validation.name != DataSplit.VALIDATION:
        raise ValueError("Expected official validation split")

    if test_quota <= 0:
        raise ValueError("Test quota must be positive")

    def build_manifest(partition: DatasetSplit):
        """Create a deterministic manifest of selected documents."""

        return [
            {
                "doc_id": record.doc_id,
                "split": record.split.value,
                "document_type": record.document_type,
                "locale": record.locale,
                "company": record.company,
                "source": record.source,
                "variant": record.variant,
                "text_sha256": hashlib.sha256(record.file_content.encode("utf-8")).hexdigest(),
            }
            for record in sorted(
                partition.records,
                key=lambda item: item.doc_id,
            )
        ]

    manifest = {
        "fingerprint_version": 1,
        "dataset_repository": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "language": "en",
        "categories": sorted(DOCUMENT_LABELS),
        "sampling_seed": sampling_seed,
        "sampling_method": SAMPLING_POLICY_VERSION,
        "preserve_official_issuer_splits": True,
        "model_text_column": "file_content",
        "train_count": len(train.records),
        "validation_count": len(validation.records),
        "test_policy": {
            "access": "deferred_until_final_selection",
            "quota_per_category": test_quota,
        },
        "train": build_manifest(train),
        "validation": build_manifest(validation),
    }

    serialized = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


# ============================================================
# TrainingData integration and lazy test loader
# ============================================================


def load_training_data(config, sampling_seed: int):
    """Build development data and provide a lazy held-out test loader."""
    from functools import lru_cache

    from agentsfer.train import TrainingData

    settings = config.dataset

    expected_settings = {
        "repository": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": "Apache-2.0",
        "text_column": "file_content",
        "label_column": "document_type",
        "language_column": "locale",
        "language_value": "en",
        "split_column": "split",
        "issuer_column": "company",
        "source_column": "source",
    }

    for field, expected in expected_settings.items():
        if getattr(settings, field) != expected:
            raise ValueError(f"Unsupported dataset configuration: {field}")

    if len(settings.categories) != len(DOCUMENT_LABELS) or set(settings.categories) != set(
        DOCUMENT_LABELS
    ):
        raise ValueError("Configured document categories do not match")

    if not settings.preserve_official_issuer_splits:
        raise ValueError("Official issuer splits must be preserved")

    if settings.test_access.allow_during_development:
        raise ValueError("Test access during development is prohibited")

    if settings.test_access.allow_for_model_selection:
        raise ValueError("Test access during model selection is prohibited")

    if not config.models.text_only:
        raise ValueError("Only document text may be used as model input")

    if not config.evaluation.final_test_evaluation_only_after_selection:
        raise ValueError("Final test evaluation must follow model selection")

    if isinstance(sampling_seed, bool) or not isinstance(sampling_seed, int) or sampling_seed < 0:
        raise ValueError("Sampling seed must be a non-negative integer")

    quotas = settings.target_rows_per_category

    train_quota = quotas[DataSplit.TRAIN]
    validation_quota = quotas[DataSplit.VALIDATION]
    test_quota = quotas[DataSplit.TEST]

    if (
        train_quota != TRAIN_QUOTA
        or validation_quota != VALIDATION_QUOTA
        or test_quota != TEST_QUOTA
    ):
        raise ValueError("Configured quotas do not match the sampling policy")

    train = build_sampled_split(
        split=DataSplit.TRAIN,
        quota=train_quota,
        seed=sampling_seed,
    )

    validation = build_sampled_split(
        split=DataSplit.VALIDATION,
        quota=validation_quota,
        seed=sampling_seed,
    )

    # Prevent duplicate text leakage during model development.

    validate_text_leakage(train, validation)

    fingerprint = compute_dataset_fingerprint(
        train=train,
        validation=validation,
        sampling_seed=sampling_seed,
        test_quota=test_quota,
    )

    development_records = (
        *train.records,
        *validation.records,
    )

    development_issuers = frozenset(
        record.company.strip().casefold() for record in development_records
    )

    development_ids = frozenset(record.doc_id for record in development_records)

    @lru_cache(maxsize=1)
    def load_test() -> DatasetSplit:
        """Acquire held-out documents only when explicitly invoked."""

        test = build_sampled_split(
            split=DataSplit.TEST,
            quota=test_quota,
            seed=sampling_seed,
            allow_test=True,
        )

        test_issuers = {record.company.strip().casefold() for record in test.records}

        test_ids = {record.doc_id for record in test.records}

        if development_issuers & test_issuers:
            raise ValueError("Issuer overlap detected in held-out test data")

        if development_ids & test_ids:
            raise ValueError("Document ID overlap detected in held-out test data")

        # Prevent duplicate text leakage during final evaluation.

        validate_text_leakage(
            train,
            validation,
            test,
        )

        return test

    return TrainingData(
        train=train,
        validation=validation,
        load_test=load_test,
        dataset_fingerprint=fingerprint,
    )


# ============================================================
# Normalized document text fingerprint
# ============================================================


def compute_text_hash(text: str) -> str:
    """Generate a normalized document text fingerprint."""
    import unicodedata

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Document text must not be empty")

    normalized_text = unicodedata.normalize("NFKC", text)

    normalized_text = " ".join(normalized_text.casefold().split())

    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


# ============================================================
# Cross-partition duplicate text leakage protection
# ============================================================


def validate_text_leakage(
    *partitions: DatasetSplit,
) -> None:
    """Reject normalized duplicate text across dataset partitions."""

    partition_hashes = {}

    for partition in partitions:
        if partition.name in partition_hashes:
            raise ValueError("Duplicate dataset partition")

        text_hashes = {compute_text_hash(record.file_content) for record in partition.records}

        for previous_name, previous_hashes in partition_hashes.items():
            overlap = text_hashes & previous_hashes

            if overlap:
                raise ValueError(
                    "Duplicate text leakage detected between "
                    f"{previous_name.value} and "
                    f"{partition.name.value}: "
                    f"{len(overlap)} overlapping text fingerprints"
                )

        partition_hashes[partition.name] = text_hashes
