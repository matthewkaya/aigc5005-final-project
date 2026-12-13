"""Compact Hugging Face classifier for the eight Agentsfer document labels.

The base checkpoint is the official Google BERT-Tiny model, which is small
enough to save as a local registry bundle. A new classification head is trained
on CPU. The base model and tokenizer are pinned to immutable Hub commits.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)
from transformers.utils import logging as transformers_logging

from agentsfer.config import AppConfig
from agentsfer.contracts import Prediction, TrainingExample
from agentsfer.registry import MAX_ARTIFACT_BYTES

transformers_logging.set_verbosity_error()

MODEL_ID = "lightweight_huggingface"
ARTIFACT_TYPE = "huggingface"
BASE_MODEL_ID = "google/bert_uncased_L-2_H-128_A-2"
BASE_MODEL_REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
TOKENIZER_ID = "google/bert_uncased_L-2_H-128_A-2"
TOKENIZER_REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
MODEL_LICENSE = "Apache-2.0"
EPOCHS = 1
LEARNING_RATE = 5e-5
BATCH_SIZE = 8
MAX_LENGTH = 128
MAX_DOCUMENT_CHARACTERS = 20_000
_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class PretrainedModelError(ValueError):
    """Raised when the pretrained model cannot train, save, or score a document."""


class _EncodedDocuments(Dataset[dict[str, list[int]]]):
    def __init__(
        self,
        examples: Sequence[TrainingExample],
        tokenizer: Any,
        label_to_id: Mapping[str, int],
        max_length: int,
    ) -> None:
        self._examples = list(examples)
        self._tokenizer = tokenizer
        self._label_to_id = label_to_id
        self._max_length = max_length

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        example = self._examples[index]
        encoded = self._tokenizer(
            example.text,
            truncation=True,
            max_length=self._max_length,
            padding=False,
        )
        encoded["labels"] = self._label_to_id[example.label]
        return dict(encoded)


class HuggingFaceDocumentClassifier:
    """Text classifier backed by a locally loaded Hugging Face sequence model."""

    model_id = MODEL_ID

    def __init__(
        self,
        classes: Sequence[str],
        *,
        source: str,
        revision: str | None,
        tokenizer_source: str,
        tokenizer_revision: str | None,
        settings: Mapping[str, Any],
    ) -> None:
        if not classes or len(set(classes)) != len(classes):
            raise PretrainedModelError("classes must be a non-empty sequence of unique labels")
        self.classes = tuple(classes)
        self._source = source
        self._revision = revision
        self._tokenizer_source = tokenizer_source
        self._tokenizer_revision = tokenizer_revision
        self._settings = dict(settings)
        self._label_to_id = {label: index for index, label in enumerate(self.classes)}
        self._tokenizer: Any = None
        self._model: Any = None
        self._fitted = False

    def fit(
        self,
        training: Sequence[TrainingExample],
        validation: Sequence[TrainingExample],
        *,
        seed: int,
    ) -> None:
        """Train the classification head on CPU. Validation is checked, not scored here."""

        if isinstance(seed, bool) or not isinstance(seed, int):
            raise PretrainedModelError("seed must be an integer")
        train_rows = self._checked_examples(training, "training")
        self._checked_examples(validation, "validation")
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        self._load(training=True)
        self._model.train()
        optimizer = torch.optim.AdamW(
            self._model.parameters(), lr=float(self._settings["learning_rate"])
        )
        generator = torch.Generator()
        generator.manual_seed(seed)
        loader = DataLoader(
            _EncodedDocuments(
                train_rows,
                self._tokenizer,
                self._label_to_id,
                int(self._settings["max_length"]),
            ),
            batch_size=int(self._settings["batch_size"]),
            shuffle=True,
            generator=generator,
            collate_fn=DataCollatorWithPadding(self._tokenizer),
        )
        for _epoch in range(int(self._settings["epochs"])):
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = self._model(**batch).loss
                loss.backward()
                optimizer.step()
        self._model.eval()
        self._fitted = True

    def predict(self, text: str) -> Prediction:
        """Return one label and a probability for every configured class."""

        if not self._fitted or self._model is None or self._tokenizer is None:
            raise PretrainedModelError("The pretrained model has not been fitted.")
        if not isinstance(text, str) or not text.strip():
            raise PretrainedModelError("Enter document text before asking for a label.")
        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=int(self._settings["max_length"]),
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = self._model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1)[0]
            total = float(probabilities.sum())
            if total <= 0:
                raise PretrainedModelError("The model returned an empty score distribution.")
            probabilities = probabilities / total
        scores = {label: float(probabilities[index]) for index, label in enumerate(self.classes)}
        label = self.classes[int(torch.argmax(probabilities))]
        return Prediction(label, scores)

    def save(self, directory: Path) -> dict[str, Path]:
        """Write the fitted model, tokenizer, and label order into one directory."""

        if not self._fitted or self._model is None or self._tokenizer is None:
            raise PretrainedModelError("The pretrained model has not been fitted.")
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(directory)
        self._tokenizer.save_pretrained(directory)
        sidecar = directory / "labels.json"
        sidecar.write_text(
            json.dumps(
                {
                    "labels": list(self.classes),
                    "max_length": int(self._settings["max_length"]),
                    "max_characters": int(self._settings["max_characters"]),
                }
            ),
            encoding="utf-8",
        )
        files = {
            path.relative_to(directory).as_posix(): path
            for path in directory.rglob("*")
            if path.is_file()
        }
        total = sum(path.stat().st_size for path in files.values())
        if total > MAX_ARTIFACT_BYTES:
            raise PretrainedModelError(
                "The saved model is larger than 90 MiB, so it cannot be stored "
                "as a local registry artifact."
            )
        return files

    @classmethod
    def load(cls, directory: Path) -> HuggingFaceDocumentClassifier:
        """Load a fitted classifier from a verified artifact directory."""

        if not directory.is_dir():
            raise PretrainedModelError("The Hugging Face artifact must be a directory.")
        sidecar = directory / "labels.json"
        if not sidecar.is_file():
            raise PretrainedModelError("The model bundle is missing labels.json.")
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PretrainedModelError("labels.json is not valid JSON.") from exc
        labels = payload.get("labels")
        if (
            not isinstance(labels, list)
            or not labels
            or any(not isinstance(item, str) for item in labels)
        ):
            raise PretrainedModelError("labels.json does not contain the configured label order.")
        settings = {
            "max_length": payload.get("max_length", MAX_LENGTH),
            "max_characters": payload.get("max_characters", MAX_DOCUMENT_CHARACTERS),
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
        }
        classifier = cls(
            labels,
            source=str(directory),
            revision=None,
            tokenizer_source=str(directory),
            tokenizer_revision=None,
            settings=settings,
        )
        classifier._load(training=False)
        config_labels = _configured_labels(classifier._model.config, len(labels))
        if config_labels != list(labels):
            raise PretrainedModelError("Saved label order does not match the model configuration.")
        classifier._fitted = True
        return classifier

    def _load(self, *, training: bool) -> None:
        tokenizer_kwargs: dict[str, str] = {}
        if self._tokenizer_revision:
            tokenizer_kwargs["revision"] = self._tokenizer_revision
        self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer_source, **tokenizer_kwargs)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.unk_token
        model_kwargs: dict[str, Any] = {}
        if self._revision:
            model_kwargs["revision"] = self._revision
        if training:
            model_kwargs.update(
                {
                    "num_labels": len(self.classes),
                    "id2label": {index: label for index, label in enumerate(self.classes)},
                    "label2id": self._label_to_id,
                    "ignore_mismatched_sizes": True,
                }
            )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self._source, **model_kwargs
        )
        self._model.to("cpu")
        self._model.eval()

    def _checked_examples(
        self, examples: Sequence[TrainingExample], split_name: str
    ) -> list[TrainingExample]:
        rows = list(examples)
        if not rows:
            raise PretrainedModelError(f"The {split_name} split has no examples.")
        allowed = set(self.classes)
        for example in rows:
            if example.label not in allowed:
                raise PretrainedModelError(
                    f"The {split_name} split has a label outside the configured classes."
                )
            if not isinstance(example.text, str) or not example.text.strip():
                raise PretrainedModelError(f"The {split_name} split has an empty document.")
        return rows


def _configured_labels(config: Any, count: int) -> list[str]:
    mapping = config.id2label
    labels: list[str] = []
    for index in range(count):
        label = mapping.get(index, mapping.get(str(index)))
        if not isinstance(label, str):
            raise PretrainedModelError("The model configuration is missing a label.")
        labels.append(label)
    return labels


class HuggingFaceTrainingAdapter:
    """Training adapter for the lightweight_huggingface candidate."""

    model_id = MODEL_ID
    artifact_type = ARTIFACT_TYPE

    def __init__(self, config: AppConfig) -> None:
        self._classes = tuple(config.dataset.categories)

    def create_model(self, seed: int) -> HuggingFaceDocumentClassifier:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise PretrainedModelError("seed must be an integer")
        return HuggingFaceDocumentClassifier(
            self._classes,
            source=BASE_MODEL_ID,
            revision=BASE_MODEL_REVISION,
            tokenizer_source=TOKENIZER_ID,
            tokenizer_revision=TOKENIZER_REVISION,
            settings=self.hyperparameters(seed),
        )

    def hyperparameters(self, seed: int) -> dict[str, Any]:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise PretrainedModelError("seed must be an integer")
        return {
            "base_model_id": BASE_MODEL_ID,
            "base_model_revision": BASE_MODEL_REVISION,
            "tokenizer_id": TOKENIZER_ID,
            "tokenizer_revision": TOKENIZER_REVISION,
            "model_license": MODEL_LICENSE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "max_length": MAX_LENGTH,
            "max_characters": MAX_DOCUMENT_CHARACTERS,
            "seed": seed,
        }

    def model_settings(self, seed: int) -> dict[str, Any]:
        return self.hyperparameters(seed)

    def save_artifacts(
        self, model: HuggingFaceDocumentClassifier, directory: Path
    ) -> dict[str, Path]:
        return model.save(Path(directory))

    def deserialize_model(self, verified_artifact: Path) -> HuggingFaceDocumentClassifier:
        return HuggingFaceDocumentClassifier.load(Path(verified_artifact))

    def resolve_external_artifact(
        self, repo_id: str, revision: str, files: tuple[str, ...]
    ) -> Path:
        """Download one immutable Hub snapshot. The registry checks the bytes next."""

        if not isinstance(repo_id, str) or "/" not in repo_id:
            raise PretrainedModelError("External model repository identifier is invalid.")
        if not isinstance(revision, str) or not _COMMIT_PATTERN.fullmatch(revision):
            raise PretrainedModelError(
                "External model revision must be a 40-character commit hash."
            )
        if not files:
            raise PretrainedModelError("External model reference has no files.")
        for name in files:
            parts = name.split("/") if isinstance(name, str) else []
            if not parts or any(part in {"", ".", ".."} for part in parts) or name.startswith("/"):
                raise PretrainedModelError("External model file name is unsafe.")
        from huggingface_hub import snapshot_download

        try:
            snapshot = snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=list(files),
            )
        except Exception as exc:
            raise PretrainedModelError("Could not download the pinned model snapshot.") from exc
        return Path(snapshot)


def build_adapter(model_id: str, config: AppConfig) -> HuggingFaceTrainingAdapter:
    """Build the adapter registered as lightweight_huggingface."""

    if model_id != MODEL_ID:
        raise PretrainedModelError("This adapter only builds the lightweight_huggingface model.")
    return HuggingFaceTrainingAdapter(config)
