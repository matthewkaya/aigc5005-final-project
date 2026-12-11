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
