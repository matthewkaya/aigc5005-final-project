"""Classical machine learning classifiers for Agentsfer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from agentsfer.config import AppConfig
from agentsfer.contracts import Prediction, TextClassifier, TrainingExample
from agentsfer.features import (
    build_tfidf_vectorizer,
    extract_labels,
    extract_texts,
    tfidf_settings,
)


class MajorityClassClassifier:
    """Deterministic majority-class baseline."""

    def __init__(self, classes: tuple[str, ...]) -> None:
        if not classes or len(set(classes)) != len(classes):
            raise ValueError("Classes must be non-empty and unique")

        self._classes = tuple(classes)
        self._majority_label: str | None = None
        self._scores: dict[str, float] = {}

    @property
    def model_id(self) -> str:
        """Return the configured model identifier."""
        return "majority_class"

    @property
    def classes(self) -> tuple[str, ...]:
        """Return the configured document categories."""
        return self._classes

    def fit(
        self,
        training: Sequence[TrainingExample],
        validation: Sequence[TrainingExample],
        *,
        seed: int,
    ) -> None:
        """Learn class frequencies using training examples only."""
        if not training:
            raise ValueError("Training examples must not be empty")

        labels = extract_labels(training)

        if set(labels) - set(self._classes):
            raise ValueError("Unknown training label")

        counts = Counter(labels)

        self._majority_label = min(
            self._classes,
            key=lambda label: (-counts[label], label),
        )

        total = len(labels)

        self._scores = {label: counts[label] / total for label in self._classes}

    def predict(self, text: str) -> Prediction:
        """Return the learned majority label and class frequencies."""
        if self._majority_label is None:
            raise RuntimeError("Classifier has not been fitted")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Prediction text must not be empty")

        return Prediction(
            label=self._majority_label,
            scores=self._scores,
        )


class TfidfLogisticRegressionClassifier:
    """Text-only TF-IDF and Logistic Regression classifier."""

    def __init__(
        self,
        classes: tuple[str, ...],
        *,
        c: float = 1.0,
        max_iter: int = 1000,
    ) -> None:
        if not classes or len(set(classes)) != len(classes):
            raise ValueError("Classes must be non-empty and unique")

        if c <= 0 or max_iter <= 0:
            raise ValueError("Invalid Logistic Regression settings")

        self._classes = tuple(classes)
        self._c = c
        self._max_iter = max_iter
        self._pipeline: Pipeline | None = None

    @property
    def model_id(self) -> str:
        """Return the configured model identifier."""
        return "tfidf_logistic_regression"

    @property
    def classes(self) -> tuple[str, ...]:
        """Return the configured document categories."""
        return self._classes

    def fit(
        self,
        training: Sequence[TrainingExample],
        validation: Sequence[TrainingExample],
        *,
        seed: int,
    ) -> None:
        """Fit TF-IDF and Logistic Regression on training data only."""
        if not training:
            raise ValueError("Training examples must not be empty")

        texts = extract_texts(training)
        labels = extract_labels(training)

        if set(labels) != set(self._classes):
            raise ValueError("Training labels must match configured classes")

        pipeline = Pipeline(
            steps=[
                ("tfidf", build_tfidf_vectorizer()),
                (
                    "classifier",
                    LogisticRegression(
                        alpha=1.0 / self._c,
                        max_iter=self._max_iter,
                        solver="lbfgs",
                        random_state=seed,
                    ),
                ),
            ]
        )

        pipeline.fit(texts, labels)
        self._pipeline = pipeline

    def predict(self, text: str) -> Prediction:
        """Predict a document category and class probabilities."""
        if self._pipeline is None:
            raise RuntimeError("Classifier has not been fitted")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Prediction text must not be empty")

        label = str(self._pipeline.predict([text])[0])

        probabilities = self._pipeline.predict_proba([text])[0]

        fitted_classes = self._pipeline.named_steps["classifier"].classes_

        scores = {
            str(class_label): float(probability)
            for class_label, probability in zip(
                fitted_classes,
                probabilities,
                strict=True,
            )
        }

        return Prediction(
            label=label,
            scores={class_label: scores[class_label] for class_label in self._classes},
        )


class TfidfLinearSVMClassifier:
    """Text-only TF-IDF and Linear Support Vector Machine classifier.

    Decision scores are normalized using softmax for compatibility
    with the Prediction contract. They are not calibrated probabilities.
    """

    def __init__(
        self,
        classes: tuple[str, ...],
        *,
        c: float = 1.0,
        max_iter: int = 5000,
    ) -> None:
        if len(classes) < 2 or len(set(classes)) != len(classes):
            raise ValueError("At least two unique classes are required")

        if not np.isfinite(c) or c <= 0 or max_iter <= 0:
            raise ValueError("Invalid Linear SVM settings")

        self._classes = tuple(classes)
        self._c = c
        self._max_iter = max_iter
        self._pipeline: Pipeline | None = None

    @property
    def model_id(self) -> str:
        """Return the configured model identifier."""
        return "tfidf_linear_svm"

    @property
    def classes(self) -> tuple[str, ...]:
        """Return the configured document categories."""
        return self._classes

    def fit(
        self,
        training: Sequence[TrainingExample],
        validation: Sequence[TrainingExample],
        *,
        seed: int,
    ) -> None:
        """Fit TF-IDF and Linear SVM on training examples only."""
        if not training:
            raise ValueError("Training examples must not be empty")

        texts = extract_texts(training)
        labels = extract_labels(training)

        if set(labels) != set(self._classes):
            raise ValueError("Training labels must match configured classes")

        pipeline = Pipeline(
            steps=[
                ("tfidf", build_tfidf_vectorizer()),
                (
                    "classifier",
                    LinearSVC(
                        C=self._c,
                        penalty="l2",
                        loss="squared_hinge",
                        dual="auto",
                        max_iter=self._max_iter,
                        random_state=seed,
                    ),
                ),
            ]
        )

        pipeline.fit(texts, labels)
        self._pipeline = pipeline

    def predict(self, text: str) -> Prediction:
        """Return a predicted label and normalized decision scores."""
        if self._pipeline is None:
            raise RuntimeError("Classifier has not been fitted")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Prediction text must not be empty")

        label = str(self._pipeline.predict([text])[0])

        fitted_classes = self._pipeline.named_steps["classifier"].classes_

        decision = np.asarray(
            self._pipeline.decision_function([text]),
            dtype=np.float64,
        )

        if len(fitted_classes) == 2:
            margin = float(decision.reshape(-1)[0])
            logits = np.array(
                [-margin, margin],
                dtype=np.float64,
            )
        else:
            logits = decision.reshape(-1)

        if logits.size != len(fitted_classes):
            raise RuntimeError("Unexpected Linear SVM score dimensions")

        if not np.all(np.isfinite(logits)):
            raise RuntimeError("Non-finite Linear SVM decision scores")

        shifted = logits - np.max(logits)
        exponentials = np.exp(shifted)
        normalized = exponentials / exponentials.sum()

        scores = {
            str(class_label): float(score)
            for class_label, score in zip(
                fitted_classes,
                normalized,
                strict=True,
            )
        }

        return Prediction(
            label=label,
            scores={class_label: scores[class_label] for class_label in self._classes},
        )


_CLASSICAL_MODELS = {
    "majority_class": MajorityClassClassifier,
    "tfidf_logistic_regression": TfidfLogisticRegressionClassifier,
    "tfidf_linear_svm": TfidfLinearSVMClassifier,
}


class ClassicalTrainingAdapter:
    """Integrate classical classifiers with Agentsfer orchestration."""

    def __init__(
        self,
        model_id: str,
        config: AppConfig,
    ) -> None:
        if model_id not in _CLASSICAL_MODELS:
            raise ValueError("Unsupported classical model identifier")

        if model_id not in config.models.candidates:
            raise ValueError("Model is not enabled in the configuration")

        if not config.models.text_only:
            raise ValueError("Classical models require text-only input")

        self._model_id = model_id
        self._classes = tuple(config.dataset.categories)
        self._c = 1.0
        self._logistic_max_iter = 1000
        self._svm_max_iter = 5000

    @property
    def model_id(self) -> str:
        """Return the configured model identifier."""
        return self._model_id

    @property
    def artifact_type(self) -> str:
        """Return the local registry artifact type."""
        return "classical"

    def create_model(self, *, seed: int) -> TextClassifier:
        """Create a new unfitted classifier."""
        if self._model_id == "majority_class":
            return MajorityClassClassifier(
                classes=self._classes,
            )

        if self._model_id == "tfidf_logistic_regression":
            return TfidfLogisticRegressionClassifier(
                classes=self._classes,
                c=self._c,
                max_iter=self._logistic_max_iter,
            )

        return TfidfLinearSVMClassifier(
            classes=self._classes,
            c=self._c,
            max_iter=self._svm_max_iter,
        )

    def hyperparameters(
        self,
        *,
        seed: int,
    ) -> Mapping[str, Any]:
        """Return reproducible training hyperparameters."""
        settings: dict[str, Any] = {
            "seed": seed,
        }

        if self._model_id == "majority_class":
            settings.update(
                {
                    "strategy": "most_frequent",
                    "tie_break": "lexicographic",
                }
            )
            return settings

        features = tfidf_settings()

        if "ngram_range" in features:
            features["ngram_range"] = list(features["ngram_range"])

        settings["tfidf"] = features

        if self._model_id == "tfidf_logistic_regression":
            settings.update(
                {
                    "C": self._c,
                    "alpha": 1.0 / self._c,
                    "solver": "lbfgs",
                    "max_iter": self._logistic_max_iter,
                    "random_state": seed,
                }
            )
        else:
            settings.update(
                {
                    "C": self._c,
                    "penalty": "l2",
                    "loss": "squared_hinge",
                    "dual": "auto",
                    "multi_class": "ovr",
                    "max_iter": self._svm_max_iter,
                    "random_state": seed,
                }
            )

        return settings

    def model_settings(
        self,
        *,
        seed: int,
    ) -> Mapping[str, Any]:
        """Return model metadata for tracking and registration."""
        score_types = {
            "majority_class": "empirical_class_frequencies",
            "tfidf_logistic_regression": "predict_proba",
            "tfidf_linear_svm": "softmax_normalized_decision_scores",
        }

        return {
            "model_id": self._model_id,
            "artifact_type": self.artifact_type,
            "classes": list(self._classes),
            "feature_fit_split": (
                "not_applicable" if self._model_id == "majority_class" else "train"
            ),
            "score_type": score_types[self._model_id],
            "probability_calibration_applied": False,
            "score_limitation": (
                "uncalibrated_svm_decision_scores"
                if self._model_id == "tfidf_linear_svm"
                else "no_additional_calibration"
            ),
            "serialization": "joblib",
            "hyperparameters": dict(self.hyperparameters(seed=seed)),
        }

    def _validate_model(
        self,
        model: TextClassifier,
    ) -> None:
        """Check classifier identity, labels, and fitted state."""
        expected_type = _CLASSICAL_MODELS[self._model_id]

        if not isinstance(model, expected_type):
            raise ValueError("Unexpected classical classifier type")

        if model.model_id != self._model_id:
            raise ValueError("Model identifier mismatch")

        if tuple(model.classes) != self._classes:
            raise ValueError("Model class mapping mismatch")

        if isinstance(model, MajorityClassClassifier):
            if model._majority_label is None:
                raise ValueError("Cannot use an unfitted classifier")
        elif model._pipeline is None:
            raise ValueError("Cannot use an unfitted classifier")

    def save_artifacts(
        self,
        model: TextClassifier,
        directory: Path,
    ) -> Mapping[str, str | Path]:
        """Save the complete fitted classifier as one local artifact."""
        self._validate_model(model)

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        artifact = directory / "model.joblib"

        if artifact.exists():
            raise FileExistsError("Model artifact already exists")

        joblib.dump(
            model,
            artifact,
            compress=3,
        )

        return {"model.joblib": artifact}

    def deserialize_model(
        self,
        verified_artifact: Path,
    ) -> TextClassifier:
        """Restore a trusted artifact after registry verification.

        Joblib must never be used to load untrusted model files.
        Registry verification must occur before this method is called.
        """
        artifact = Path(verified_artifact)

        if artifact.is_symlink() or not artifact.is_file():
            raise ValueError("Expected a verified regular model file")

        if artifact.suffix != ".joblib":
            raise ValueError("Unsupported classical artifact format")

        model = joblib.load(artifact)

        self._validate_model(model)

        return model

    def resolve_external_artifact(
        self,
        repo_id: str,
        revision: str,
        files: tuple[str, ...],
    ) -> str | Path:
        """Classical models do not use external Hub artifacts."""
        raise NotImplementedError("Classical models use local registry artifacts only")


def build_adapter(
    model_id: str,
    config: AppConfig,
) -> ClassicalTrainingAdapter:
    """Build a classical adapter for the training orchestration."""
    return ClassicalTrainingAdapter(
        model_id=model_id,
        config=config,
    )
