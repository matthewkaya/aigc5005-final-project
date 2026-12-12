"""Tests for Ibrahim's document sampling pipeline."""

import pytest
from agentsfer.contracts import DataSplit, DocumentRecord
from agentsfer.data import sample_documents


def make_records():
    """Create synthetic documents for testing."""
    return [
        DocumentRecord(
            doc_id=f"doc-{i}",
            split=DataSplit.TRAIN,
            document_type="invoice",
            locale="en",
            company=f"company-{i}",
            source="synthetic_fixture",
            file_content=f"Synthetic invoice number {i}",
        )
        for i in range(10)
    ]


def test_deterministic_sampling():
    records = make_records()

    first = sample_documents(records, DataSplit.TRAIN, "invoice", 5, 42)

    second = sample_documents(reversed(records), DataSplit.TRAIN, "invoice", 5, 42)

    assert first == second
    assert len(first.records) == 5


@pytest.mark.parametrize("quota", [0, -1, 11])
def test_invalid_sampling_quota(quota):
    with pytest.raises(ValueError):
        sample_documents(
            make_records(),
            DataSplit.TRAIN,
            "invoice",
            quota,
            42,
        )


def test_duplicate_document_ids():
    records = make_records()
    records.append(records[0])

    with pytest.raises(ValueError, match="Duplicate"):
        sample_documents(records, DataSplit.TRAIN, "invoice", 5, 42)


def test_retry_success_after_failure():
    """Verify recovery from temporary connection failures."""
    from agentsfer.data import retry_operation

    attempts = []

    def operation():
        attempts.append(1)

        if len(attempts) < 3:
            raise ConnectionError("Temporary connection failure")

        return "success"

    result = retry_operation(
        operation,
        max_attempts=4,
        base_delay=0,
    )

    assert result == "success"
    assert len(attempts) == 3


def test_retry_attempt_limit():
    """Verify that retries stop at the configured limit."""
    from agentsfer.data import retry_operation

    attempts = []

    def operation():
        attempts.append(1)
        raise ConnectionError("Persistent connection failure")

    with pytest.raises(ConnectionError):
        retry_operation(
            operation,
            max_attempts=4,
            base_delay=0,
        )

    assert len(attempts) == 4


def test_retry_non_retryable_error():
    """Verify that permanent errors are not retried."""
    from agentsfer.data import retry_operation

    attempts = []

    def operation():
        attempts.append(1)
        raise ValueError("Invalid dataset configuration")

    with pytest.raises(ValueError):
        retry_operation(operation, base_delay=0)

    assert len(attempts) == 1


def test_retry_http_429():
    """Verify recovery from HTTP 429 rate limiting."""
    import httpx
    from agentsfer.data import retry_operation

    attempts = []

    def operation():
        attempts.append(1)

        if len(attempts) == 1:
            request = httpx.Request("GET", "https://huggingface.co")
            response = httpx.Response(429, request=request)
            response.raise_for_status()

        return "success"

    assert retry_operation(operation, base_delay=0) == "success"
    assert len(attempts) == 2


def make_projected_row():
    """Create a synthetic projected document for conversion tests."""
    return {
        "doc_id": "synthetic-invoice-001",
        "split": "train",
        "document_type": "invoice",
        "locale": "en",
        "company": "synthetic-company",
        "source": "synthetic_fixture",
        "variant": "standard",
        "layout": "standard",
        "theme": "default",
        "file_content": "Synthetic invoice for testing purposes.",
    }


def test_valid_document_record_conversion():
    """Verify successful conversion into the team contract."""
    from agentsfer.data import row_to_document_record

    row = make_projected_row()
    record = row_to_document_record(row)

    assert isinstance(record, DocumentRecord)
    assert record.doc_id == row["doc_id"]
    assert record.split == DataSplit.TRAIN
    assert record.document_type == "invoice"
    assert record.locale == "en"
    assert record.company == row["company"]
    assert record.source == row["source"]
    assert record.variant == row["variant"]
    assert record.model_text == row["file_content"]


@pytest.mark.parametrize(
    "field",
    [
        "doc_id",
        "split",
        "document_type",
        "locale",
        "company",
        "source",
        "file_content",
    ],
)
def test_missing_required_document_field(field):
    """Reject documents with missing required fields."""
    from agentsfer.data import row_to_document_record

    row = make_projected_row()
    del row[field]

    with pytest.raises(ValueError, match=field):
        row_to_document_record(row)


@pytest.mark.parametrize(
    "field, value",
    [
        ("file_content", ""),
        ("file_content", "   "),
        ("file_content", None),
        ("file_content", 123),
        ("locale", "fr"),
        ("document_type", "unknown"),
        ("split", "invalid"),
        ("variant", 123),
    ],
)
def test_invalid_document_field(field, value):
    """Reject invalid document values."""
    from agentsfer.data import row_to_document_record

    row = make_projected_row()
    row[field] = value

    with pytest.raises(ValueError):
        row_to_document_record(row)


def test_optional_document_variant():
    """Allow documents without optional variant metadata."""
    from agentsfer.data import row_to_document_record

    row = make_projected_row()
    del row["variant"]

    record = row_to_document_record(row)

    assert record.variant is None


def make_balanced_projected_rows(label, split, count=5):
    """Create synthetic documents for a specific class and split."""

    rows = []

    for index in range(count):
        row = make_projected_row()

        row.update(
            {
                "doc_id": f"{split.value}-{label}-{index}",
                "split": split.value,
                "document_type": label,
                "company": f"{split.value}-company-{index}",
                "file_content": (f"Synthetic {label} document number {index}"),
            }
        )

        rows.append(row)

    return rows


@pytest.mark.parametrize(
    "split, quota",
    [
        (DataSplit.TRAIN, 3),
        (DataSplit.VALIDATION, 2),
    ],
)
def test_balanced_dataset_construction(monkeypatch, split, quota):
    """Verify equal document counts across all eight classes."""
    from collections import Counter

    from agentsfer import data

    monkeypatch.setattr(
        data,
        "read_projected_rows",
        make_balanced_projected_rows,
    )

    result = data.build_sampled_split(
        split=split,
        quota=quota,
        seed=42,
    )

    counts = Counter(record.document_type for record in result.records)

    assert result.name == split
    assert len(result.records) == 8 * quota

    assert counts == {label: quota for label in data.DOCUMENT_LABELS}

    assert all(record.locale == "en" for record in result.records)

    assert all(record.split == split for record in result.records)


def test_balanced_sampling_is_deterministic(monkeypatch):
    """Verify reproducibility regardless of source row order."""
    from agentsfer import data

    monkeypatch.setattr(
        data,
        "read_projected_rows",
        make_balanced_projected_rows,
    )

    first = data.build_sampled_split(
        DataSplit.TRAIN,
        quota=3,
        seed=42,
    )

    def reversed_rows(label, split):
        return reversed(make_balanced_projected_rows(label, split))

    monkeypatch.setattr(
        data,
        "read_projected_rows",
        reversed_rows,
    )

    second = data.build_sampled_split(
        DataSplit.TRAIN,
        quota=3,
        seed=42,
    )

    assert first == second


def test_balanced_sampling_insufficient_documents(monkeypatch):
    """Reject insufficient class counts without reducing quotas."""
    from agentsfer import data

    monkeypatch.setattr(
        data,
        "read_projected_rows",
        make_balanced_projected_rows,
    )

    with pytest.raises(
        ValueError,
        match="Insufficient English documents",
    ):
        data.build_sampled_split(
            DataSplit.TRAIN,
            quota=6,
            seed=42,
        )


@pytest.mark.parametrize("quota", [0, -1])
def test_balanced_sampling_invalid_quota(quota):
    """Reject invalid sampling quotas."""
    from agentsfer import data

    with pytest.raises(
        ValueError,
        match="Sampling quota must be positive",
    ):
        data.build_sampled_split(
            DataSplit.TRAIN,
            quota=quota,
            seed=42,
        )


def test_balanced_sampling_blocks_test_access(monkeypatch):
    """Prevent premature access to held-out test documents."""
    from agentsfer import data

    def forbidden_access(*args, **kwargs):
        pytest.fail("Held-out test acquisition was attempted")

    monkeypatch.setattr(
        data,
        "read_projected_rows",
        forbidden_access,
    )

    with pytest.raises(ValueError, match="Test acquisition"):
        data.build_sampled_split(
            DataSplit.TEST,
            quota=2,
            seed=42,
        )


def make_fingerprint_partitions():
    """Create synthetic development partitions."""
    from agentsfer.contracts import DatasetSplit
    from agentsfer.data import row_to_document_record

    train = DatasetSplit(
        name=DataSplit.TRAIN,
        records=tuple(
            row_to_document_record(row)
            for row in make_balanced_projected_rows("invoice", DataSplit.TRAIN)
        ),
    )

    validation = DatasetSplit(
        name=DataSplit.VALIDATION,
        records=tuple(
            row_to_document_record(row)
            for row in make_balanced_projected_rows("invoice", DataSplit.VALIDATION)
        ),
    )

    return train, validation


def test_fingerprint_format():
    """Verify the SHA-256 fingerprint format."""
    from agentsfer.data import compute_dataset_fingerprint

    train, validation = make_fingerprint_partitions()

    fingerprint = compute_dataset_fingerprint(train, validation, sampling_seed=42)

    assert len(fingerprint) == 64
    assert all(character in "0123456789abcdef" for character in fingerprint)


def test_fingerprint_reproducibility():
    """Verify identical inputs produce identical fingerprints."""
    from agentsfer.data import compute_dataset_fingerprint

    train, validation = make_fingerprint_partitions()

    first = compute_dataset_fingerprint(train, validation, sampling_seed=42)

    second = compute_dataset_fingerprint(train, validation, sampling_seed=42)

    assert first == second


def test_fingerprint_order_independence():
    """Verify document ordering does not change the fingerprint."""
    from agentsfer.contracts import DatasetSplit
    from agentsfer.data import compute_dataset_fingerprint

    train, validation = make_fingerprint_partitions()

    reversed_train = DatasetSplit(
        name=DataSplit.TRAIN,
        records=tuple(reversed(train.records)),
    )

    reversed_validation = DatasetSplit(
        name=DataSplit.VALIDATION,
        records=tuple(reversed(validation.records)),
    )

    first = compute_dataset_fingerprint(train, validation, sampling_seed=42)

    second = compute_dataset_fingerprint(
        reversed_train,
        reversed_validation,
        sampling_seed=42,
    )

    assert first == second


def test_fingerprint_changes_with_seed():
    """Verify sampling seed changes affect the fingerprint."""
    from agentsfer.data import compute_dataset_fingerprint

    train, validation = make_fingerprint_partitions()

    first = compute_dataset_fingerprint(train, validation, sampling_seed=42)

    second = compute_dataset_fingerprint(train, validation, sampling_seed=123)

    assert first != second


def test_fingerprint_changes_with_document_text():
    """Verify document content changes affect the fingerprint."""
    from dataclasses import replace

    from agentsfer.contracts import DatasetSplit
    from agentsfer.data import compute_dataset_fingerprint

    train, validation = make_fingerprint_partitions()

    modified_record = replace(
        train.records[0],
        file_content="Modified synthetic document text.",
    )

    modified_train = DatasetSplit(
        name=DataSplit.TRAIN,
        records=(modified_record, *train.records[1:]),
    )

    first = compute_dataset_fingerprint(train, validation, sampling_seed=42)

    second = compute_dataset_fingerprint(modified_train, validation, sampling_seed=42)

    assert first != second


def test_fingerprint_changes_with_test_policy():
    """Verify planned test quota changes affect the fingerprint."""
    from agentsfer.data import compute_dataset_fingerprint

    train, validation = make_fingerprint_partitions()

    first = compute_dataset_fingerprint(train, validation, sampling_seed=42, test_quota=100)

    second = compute_dataset_fingerprint(train, validation, sampling_seed=42, test_quota=101)

    assert first != second


def test_fingerprint_does_not_access_test_data(monkeypatch):
    """Ensure fingerprint generation performs no dataset acquisition."""
    from agentsfer import data

    train, validation = make_fingerprint_partitions()

    def forbidden_access(*args, **kwargs):
        pytest.fail("Unexpected dataset acquisition")

    monkeypatch.setattr(data, "read_projected_rows", forbidden_access)

    monkeypatch.setattr(data, "cache_projected_shard", forbidden_access)

    monkeypatch.setattr(data, "list_parquet_shards", forbidden_access)

    fingerprint = data.compute_dataset_fingerprint(train, validation, sampling_seed=42)

    assert len(fingerprint) == 64


def test_sampled_split_blocks_test_by_default(monkeypatch):
    """Prevent test acquisition during model development."""
    from agentsfer import data

    def forbidden_reader(*args, **kwargs):
        pytest.fail("Test data must not be accessed")

    monkeypatch.setattr(
        data,
        "read_projected_rows",
        forbidden_reader,
    )

    with pytest.raises(ValueError, match="deferred"):
        data.build_sampled_split(
            split=DataSplit.TEST,
            quota=1,
            seed=42,
        )


def test_sampled_split_allows_explicit_test_access(monkeypatch):
    """Verify controlled test access using synthetic fixtures."""
    from agentsfer import data

    calls = []

    def fake_reader(label, split, *, allow_test=False):
        calls.append((label, split, allow_test))

        yield {
            "doc_id": f"test-{label}-001",
            "split": split.value,
            "document_type": label,
            "locale": "en",
            "company": "synthetic-test-company",
            "source": "synthetic_fixture",
            "variant": None,
            "file_content": f"Synthetic {label} document",
        }

    monkeypatch.setattr(
        data,
        "read_projected_rows",
        fake_reader,
    )

    result = data.build_sampled_split(
        split=DataSplit.TEST,
        quota=1,
        seed=42,
        allow_test=True,
    )

    assert result.name == DataSplit.TEST
    assert len(result.records) == len(data.DOCUMENT_LABELS)

    assert len(calls) == len(data.DOCUMENT_LABELS)

    assert all(split == DataSplit.TEST and allowed for _, split, allowed in calls)

    assert {record.document_type for record in result.records} == set(data.DOCUMENT_LABELS)


def test_load_training_data_defers_test_access(monkeypatch):
    """Verify TrainingData integration without accessing real documents."""
    from agentsfer import data
    from agentsfer.config import load_config
    from agentsfer.contracts import DatasetSplit, DocumentRecord
    from agentsfer.train import TrainingData

    config = load_config(env={})

    calls = []

    def fake_build_sampled_split(
        split,
        quota,
        seed=42,
        *,
        allow_test=False,
    ):
        calls.append((split, quota, seed, allow_test))

        records = tuple(
            DocumentRecord(
                doc_id=f"{split.value}-{label}-001",
                split=split,
                document_type=label,
                locale="en",
                company=f"synthetic-{split.value}-company",
                source="synthetic_fixture",
                file_content=(f"Synthetic {split.value} {label} document"),
                variant=None,
            )
            for label in data.DOCUMENT_LABELS
        )

        return DatasetSplit(
            name=split,
            records=records,
        )

    monkeypatch.setattr(
        data,
        "build_sampled_split",
        fake_build_sampled_split,
    )

    result = data.load_training_data(
        config=config,
        sampling_seed=42,
    )

    assert isinstance(result, TrainingData)

    assert result.train.name == DataSplit.TRAIN

    assert result.validation.name == DataSplit.VALIDATION

    assert callable(result.load_test)

    assert len(result.dataset_fingerprint) == 64

    assert calls == [
        (DataSplit.TRAIN, 750, 42, False),
        (DataSplit.VALIDATION, 150, 42, False),
    ]

    fingerprint_before_test = result.dataset_fingerprint

    test_partition = result.load_test()

    assert test_partition.name == DataSplit.TEST

    assert len(test_partition.records) == len(data.DOCUMENT_LABELS)

    assert calls == [
        (DataSplit.TRAIN, 750, 42, False),
        (DataSplit.VALIDATION, 150, 42, False),
        (DataSplit.TEST, 100, 42, True),
    ]

    assert result.dataset_fingerprint == fingerprint_before_test

    # Verify that repeated access reuses the cached test partition.

    assert result.load_test() is test_partition

    assert len(calls) == 3


@pytest.mark.parametrize(
    ("overlap_type", "expected_error"),
    [
        ("issuer", "Issuer overlap"),
        ("document_id", "Document ID overlap"),
    ],
)
def test_lazy_test_loader_rejects_leakage(
    monkeypatch,
    overlap_type,
    expected_error,
):
    """Reject issuer and document ID leakage in held-out data."""
    from agentsfer import data
    from agentsfer.config import load_config
    from agentsfer.contracts import DatasetSplit, DocumentRecord

    config = load_config(env={})

    calls = []

    def fake_build_sampled_split(
        split,
        quota,
        seed=42,
        *,
        allow_test=False,
    ):
        calls.append(split)

        records = []

        for label in data.DOCUMENT_LABELS:
            doc_id = f"{split.value}-{label}-001"

            company = f"synthetic-{split.value}-company"

            if split == DataSplit.TEST:
                if overlap_type == "issuer":
                    company = "synthetic-train-company"

                elif overlap_type == "document_id":
                    doc_id = f"train-{label}-001"

            records.append(
                DocumentRecord(
                    doc_id=doc_id,
                    split=split,
                    document_type=label,
                    locale="en",
                    company=company,
                    source="synthetic_fixture",
                    file_content=(f"Synthetic {split.value} {label} document"),
                    variant=None,
                )
            )

        return DatasetSplit(
            name=split,
            records=tuple(records),
        )

    monkeypatch.setattr(
        data,
        "build_sampled_split",
        fake_build_sampled_split,
    )

    result = data.load_training_data(
        config=config,
        sampling_seed=42,
    )

    # Confirm that test data remains untouched during development.

    assert calls == [
        DataSplit.TRAIN,
        DataSplit.VALIDATION,
    ]

    # Confirm that leakage is rejected during explicit test loading.

    with pytest.raises(ValueError, match=expected_error):
        result.load_test()

    assert calls == [
        DataSplit.TRAIN,
        DataSplit.VALIDATION,
        DataSplit.TEST,
    ]


def test_compute_text_hash_normalizes_text():
    """Verify normalization of capitalization and whitespace."""
    from agentsfer.data import compute_text_hash

    first = "INVOICE 123\nTotal: $500"

    second = "invoice 123   total: $500"

    assert compute_text_hash(first) == compute_text_hash(second)


def test_compute_text_hash_distinguishes_documents():
    """Verify that different document content produces different hashes."""
    from agentsfer.data import compute_text_hash

    first = "Invoice 123 Total: $500"

    second = "Invoice 456 Total: $900"

    assert compute_text_hash(first) != compute_text_hash(second)


def test_compute_text_hash_rejects_empty_text():
    """Reject empty or whitespace-only document content."""
    from agentsfer.data import compute_text_hash

    with pytest.raises(ValueError, match="empty"):
        compute_text_hash("   ")


def test_validate_text_leakage_rejects_duplicates():
    """Reject normalized duplicate text across official partitions."""
    from agentsfer.contracts import DatasetSplit, DocumentRecord
    from agentsfer.data import validate_text_leakage

    train = DatasetSplit(
        name=DataSplit.TRAIN,
        records=(
            DocumentRecord(
                doc_id="train-001",
                split=DataSplit.TRAIN,
                document_type="invoice",
                locale="en",
                company="training-company",
                source="synthetic_fixture",
                file_content="INVOICE 123\nTotal: $500",
                variant=None,
            ),
        ),
    )

    validation = DatasetSplit(
        name=DataSplit.VALIDATION,
        records=(
            DocumentRecord(
                doc_id="validation-001",
                split=DataSplit.VALIDATION,
                document_type="invoice",
                locale="en",
                company="validation-company",
                source="synthetic_fixture",
                file_content="invoice 123   total: $500",
                variant=None,
            ),
        ),
    )

    with pytest.raises(
        ValueError,
        match="Duplicate text leakage detected",
    ):
        validate_text_leakage(train, validation)


def test_validate_text_leakage_accepts_distinct_documents():
    """Accept distinct document content across dataset partitions."""
    from agentsfer.contracts import DatasetSplit, DocumentRecord
    from agentsfer.data import validate_text_leakage

    train = DatasetSplit(
        name=DataSplit.TRAIN,
        records=(
            DocumentRecord(
                doc_id="train-001",
                split=DataSplit.TRAIN,
                document_type="invoice",
                locale="en",
                company="training-company",
                source="synthetic_fixture",
                file_content="Invoice 123 Total: $500",
                variant=None,
            ),
        ),
    )

    validation = DatasetSplit(
        name=DataSplit.VALIDATION,
        records=(
            DocumentRecord(
                doc_id="validation-001",
                split=DataSplit.VALIDATION,
                document_type="invoice",
                locale="en",
                company="validation-company",
                source="synthetic_fixture",
                file_content="Invoice 456 Total: $900",
                variant=None,
            ),
        ),
    )

    assert validate_text_leakage(train, validation) is None


@pytest.mark.parametrize("heldout_issuer", ["development-issuer", "separate-issuer"])
def test_exact_text_overlap_ignores_document_id_and_issuer(heldout_issuer: str) -> None:
    """Hash-based leakage checks catch shared text across different IDs and issuers."""
    from agentsfer.contracts import DatasetSplit, DocumentRecord
    from agentsfer.data import validate_text_leakage

    text = "Synthetic exact overlap with private identifiers removed from assertion output"
    development = DatasetSplit(
        DataSplit.TRAIN,
        (
            DocumentRecord(
                doc_id="development-document",
                split=DataSplit.TRAIN,
                document_type="invoice",
                locale="en",
                company="development-issuer",
                source="synthetic_fixture",
                file_content=text,
            ),
        ),
    )
    heldout = DatasetSplit(
        DataSplit.TEST,
        (
            DocumentRecord(
                doc_id="different-heldout-document",
                split=DataSplit.TEST,
                document_type="invoice",
                locale="en",
                company=heldout_issuer,
                source="synthetic_fixture",
                file_content=text,
            ),
        ),
    )
    with pytest.raises(ValueError, match="Duplicate text leakage detected"):
        validate_text_leakage(development, heldout)


@pytest.mark.parametrize(
    "duplicate_split",
    [
        DataSplit.VALIDATION,
        DataSplit.TEST,
    ],
)
def test_training_data_rejects_duplicate_text(
    monkeypatch,
    duplicate_split,
):
    """Reject duplicate text during development or final evaluation."""
    from agentsfer import data
    from agentsfer.config import load_config
    from agentsfer.contracts import DatasetSplit, DocumentRecord

    config = load_config(env={})

    calls = []

    def fake_build_sampled_split(
        split,
        quota,
        seed=42,
        *,
        allow_test=False,
    ):
        calls.append(split)

        records = []

        for label in data.DOCUMENT_LABELS:
            content = f"Synthetic {split.value} {label} document"

            if split == duplicate_split:
                content = f"SYNTHETIC TRAIN {label.upper()} DOCUMENT"

            records.append(
                DocumentRecord(
                    doc_id=f"{split.value}-{label}-001",
                    split=split,
                    document_type=label,
                    locale="en",
                    company=f"synthetic-{split.value}-company",
                    source="synthetic_fixture",
                    file_content=content,
                    variant=None,
                )
            )

        return DatasetSplit(
            name=split,
            records=tuple(records),
        )

    monkeypatch.setattr(
        data,
        "build_sampled_split",
        fake_build_sampled_split,
    )

    if duplicate_split == DataSplit.VALIDATION:
        with pytest.raises(
            ValueError,
            match="Duplicate text leakage detected",
        ):
            data.load_training_data(
                config=config,
                sampling_seed=42,
            )

        assert calls == [
            DataSplit.TRAIN,
            DataSplit.VALIDATION,
        ]

    else:
        result = data.load_training_data(
            config=config,
            sampling_seed=42,
        )

        assert calls == [
            DataSplit.TRAIN,
            DataSplit.VALIDATION,
        ]

        with pytest.raises(
            ValueError,
            match="Duplicate text leakage detected",
        ):
            result.load_test()

        assert calls == [
            DataSplit.TRAIN,
            DataSplit.VALIDATION,
            DataSplit.TEST,
        ]
