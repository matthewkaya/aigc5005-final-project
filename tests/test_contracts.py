"""Behavioral tests for shared data, model, prediction, and experiment contracts."""

from collections.abc import Sequence

import pytest
from agentsfer.contracts import (
    DatasetPartitions,
    DatasetSplit,
    DataSplit,
    DocumentRecord,
    ExperimentResult,
    LatencySummary,
    Prediction,
    TextClassifier,
    TrainingExample,
    validate_metric_value,
)


def make_record(
    doc_id: str,
    split: DataSplit,
    company: str,
    *,
    text: str = "Invoice text",
    label: str = "invoice",
) -> DocumentRecord:
    return DocumentRecord(
        doc_id=doc_id,
        split=split,
        document_type=label,
        locale="en",
        company=company,
        source="adventureworks",
        file_content=text,
    )


def make_partition(name: DataSplit, doc_id: str, company: str) -> DatasetSplit:
    return DatasetSplit(name=name, records=(make_record(doc_id, name, company),))


def test_document_record_exposes_only_file_content_as_model_text() -> None:
    record = make_record("doc-1", DataSplit.TRAIN, "issuer-a", text="Visible invoice text")

    assert record.model_text == "Visible invoice text"
    assert record.to_training_example() == TrainingExample(
        text="Visible invoice text", label="invoice"
    )


@pytest.mark.parametrize(
    "field",
    ["doc_id", "document_type", "locale", "company", "source", "file_content"],
)
def test_document_record_rejects_missing_required_fields(field: str) -> None:
    values = {
        "doc_id": "doc-1",
        "split": DataSplit.TRAIN,
        "document_type": "invoice",
        "locale": "en",
        "company": "issuer-a",
        "source": "adventureworks",
        "file_content": "Invoice text",
    }
    values[field] = "  "

    with pytest.raises(ValueError, match="non-empty"):
        DocumentRecord(**values)


def test_test_record_cannot_be_converted_to_a_training_example() -> None:
    record = make_record("test-1", DataSplit.TEST, "issuer-test")

    with pytest.raises(ValueError, match="Test records"):
        record.to_training_example()


def test_dataset_split_rejects_record_from_another_split() -> None:
    record = make_record("doc-1", DataSplit.TRAIN, "issuer-a")

    with pytest.raises(ValueError, match="belongs to train"):
        DatasetSplit(name=DataSplit.VALIDATION, records=(record,))


def test_dataset_split_rejects_duplicate_document_ids() -> None:
    records = (
        make_record("same-id", DataSplit.TRAIN, "issuer-a"),
        make_record("same-id", DataSplit.TRAIN, "issuer-b"),
    )

    with pytest.raises(ValueError, match="Duplicate document ID"):
        DatasetSplit(name=DataSplit.TRAIN, records=records)


def test_dataset_partitions_accept_disjoint_official_issuers() -> None:
    partitions = DatasetPartitions(
        train=make_partition(DataSplit.TRAIN, "train-1", "issuer-train"),
        validation=make_partition(DataSplit.VALIDATION, "validation-1", "issuer-validation"),
        test=make_partition(DataSplit.TEST, "test-1", "issuer-test"),
    )

    assert len(partitions.train.training_examples()) == 1
    assert partitions.validation.training_examples()[0].text == "Invoice text"
    with pytest.raises(ValueError, match="reserved for final evaluation"):
        partitions.test.training_examples()


def test_dataset_partitions_reject_issuer_overlap_case_insensitively() -> None:
    with pytest.raises(ValueError, match="Issuer overlap"):
        DatasetPartitions(
            train=make_partition(DataSplit.TRAIN, "train-1", "Shared-Issuer"),
            validation=make_partition(DataSplit.VALIDATION, "validation-1", "shared-issuer"),
            test=make_partition(DataSplit.TEST, "test-1", "issuer-test"),
        )


def test_dataset_partitions_reject_cross_split_document_ids() -> None:
    with pytest.raises(ValueError, match="occurs in multiple splits"):
        DatasetPartitions(
            train=make_partition(DataSplit.TRAIN, "same-id", "issuer-train"),
            validation=make_partition(DataSplit.VALIDATION, "same-id", "issuer-validation"),
            test=make_partition(DataSplit.TEST, "test-1", "issuer-test"),
        )


def test_prediction_has_normalized_immutable_probabilities() -> None:
    prediction = Prediction(label="invoice", scores={"invoice": 0.8, "receipt": 0.2})

    assert prediction.confidence == pytest.approx(0.8)
    with pytest.raises(TypeError):
        prediction.scores["invoice"] = 0.5  # type: ignore[index]


@pytest.mark.parametrize(
    "label,scores",
    [
        ("missing", {"invoice": 1.0}),
        ("invoice", {"invoice": 0.8, "receipt": 0.3}),
        ("invoice", {"invoice": float("nan")}),
    ],
)
def test_prediction_rejects_invalid_probability_outputs(
    label: str, scores: dict[str, float]
) -> None:
    with pytest.raises(ValueError):
        Prediction(label=label, scores=scores)


def test_latency_summary_checks_percentiles_and_sample_count() -> None:
    summary = LatencySummary(p50_ms=80.0, p95_ms=190.0, sample_count=500)

    assert summary.device == "cpu"
    assert summary.batch_size == 1
    with pytest.raises(ValueError, match="greater than or equal"):
        LatencySummary(p50_ms=100.0, p95_ms=90.0, sample_count=500)
    with pytest.raises(ValueError, match="sample_count"):
        LatencySummary(p50_ms=80.0, p95_ms=190.0, sample_count=0)


def test_experiment_result_requires_macro_f1_and_validates_metrics() -> None:
    result = ExperimentResult(
        run_id="run-1",
        model_id="tfidf-logreg",
        data_revision="0e9f5198e7e09f858834e544f96ec12436fdbb5e",
        code_commit="abc123",
        sampling_seed=42,
        model_seed=17,
        evaluation_split=DataSplit.VALIDATION,
        metrics={
            "macro_f1": 0.86,
            "accuracy": 0.88,
            "validation_loss": 1.37,
            "latency_per_document_ms": 18.4,
        },
        latency=LatencySummary(p50_ms=80.0, p95_ms=190.0, sample_count=500),
    )

    assert result.metrics["macro_f1"] == pytest.approx(0.86)
    assert result.metrics["validation_loss"] == pytest.approx(1.37)
    with pytest.raises(ValueError, match="macro_f1"):
        ExperimentResult(
            run_id="run-2",
            model_id="tfidf-svm",
            data_revision="revision",
            code_commit="abc123",
            sampling_seed=42,
            model_seed=17,
            evaluation_split=DataSplit.VALIDATION,
            metrics={"accuracy": 0.9},
        )
    with pytest.raises(ValueError, match="validation or final test"):
        ExperimentResult(
            run_id="run-3",
            model_id="tfidf-svm",
            data_revision="revision",
            code_commit="abc123",
            sampling_seed=42,
            model_seed=17,
            evaluation_split=DataSplit.TRAIN,
            metrics={"macro_f1": 0.9},
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("macro_f1", 1.01),
        ("accuracy", -0.01),
        ("validation_loss", -0.1),
        ("latency_per_document_ms", -1),
        ("training_duration_seconds", float("nan")),
        ("latency_per_document_ms", float("inf")),
    ],
)
def test_shared_metric_semantics_reject_invalid_values(name: str, value: float) -> None:
    with pytest.raises(ValueError):
        validate_metric_value(name, value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("macro_f1", 0.85),
        ("loss", 1.5),
        ("latency_per_document_ms", 21.0),
        ("training_duration_seconds", 0.0),
        ("pearson_correlation", -0.25),
    ],
)
def test_shared_metric_semantics_accept_supported_values(name: str, value: float) -> None:
    assert validate_metric_value(name, value) == pytest.approx(value)


class ExampleClassifier:
    """Minimal structural implementation used to type-check the shared protocol."""

    model_id = "example"
    classes = ("invoice", "receipt")

    def fit(
        self,
        training: Sequence[TrainingExample],
        validation: Sequence[TrainingExample],
        *,
        seed: int,
    ) -> None:
        assert training
        assert validation
        assert seed == 42

    def predict(self, text: str) -> Prediction:
        assert text
        return Prediction(label="invoice", scores={"invoice": 0.7, "receipt": 0.3})


def test_classifier_implementation_uses_the_shared_text_contract() -> None:
    model = ExampleClassifier()
    assert isinstance(model, TextClassifier)
    model.fit(
        [TrainingExample(text="Invoice text", label="invoice")],
        [TrainingExample(text="Receipt text", label="receipt")],
        seed=42,
    )

    assert model.predict("Invoice text").label == "invoice"
