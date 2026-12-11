"""Reproducible data acquisition and sampling for Agentsfer."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from agentsfer.contracts import DatasetSplit, DataSplit, DocumentRecord

# Pinned dataset acquisition settings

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

    return DatasetSplit(name=split, records=tuple(selected))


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


def read_projected_rows(label: str, split: DataSplit):
    """Read English documents from revision-specific cached shards."""
    import pyarrow.parquet as pq

    split = DataSplit(split)

    if split == DataSplit.TEST:
        raise ValueError("Test acquisition is deferred until final evaluation")

    shards = list_parquet_shards(label, split)

    for shard in shards:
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


def cache_projected_shard(shard: str):
    """Cache selected Parquet columns outside the repository."""
    import tempfile
    from pathlib import Path

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    if not shard.startswith("data/") or not shard.endswith(".parquet"):
        raise ValueError("Invalid dataset shard")

    if Path(shard).name.startswith("test-"):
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
