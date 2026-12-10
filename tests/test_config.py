"""Configuration loading and safety policy tests."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from agentsfer.config import ConfigurationError, load_config
from agentsfer.contracts import DataSplit

BASE_CONFIG = Path(__file__).parents[1] / "configs" / "base.yaml"


def _copy_config(tmp_path: Path) -> Path:
    target = tmp_path / "config.yaml"
    shutil.copyfile(BASE_CONFIG, target)
    return target


def _edit(path: Path, old: str, new: str) -> None:
    content = path.read_text(encoding="utf-8")
    assert old in content
    path.write_text(content.replace(old, new, 1), encoding="utf-8")


def test_loads_typed_default_configuration() -> None:
    config = load_config()

    assert config.project.random_seed == 42
    assert config.dataset.revision == "0e9f5198e7e09f858834e544f96ec12436fdbb5e"
    assert len(config.dataset.categories) == 8
    assert config.dataset.target_rows_per_category == {
        DataSplit.TRAIN: 750,
        DataSplit.VALIDATION: 150,
        DataSplit.TEST: 100,
    }
    assert config.models.text_only is True
    assert config.evaluation.primary_metric == "macro_f1"
    assert config.tracking.directory == Path("reports/experiments")
    assert config.registry.model_cards_directory == Path("registry/model_cards")


def test_environment_overrides_nested_values_and_lists() -> None:
    config = load_config(
        env={
            "AGENTSFER__PROJECT__RANDOM_SEED": "73",
            "AGENTSFER__DATASET__TARGET_ROWS_PER_CATEGORY__TRAIN": "700",
            "AGENTSFER__MODELS__PRETRAINED_TRAINING_SEEDS": "3,5,8",
            "AGENTSFER__REPRODUCIBILITY__DETERMINISTIC_ALGORITHMS": "false",
        }
    )

    assert config.project.random_seed == 73
    assert config.dataset.target_rows_per_category[DataSplit.TRAIN] == 700
    assert config.models.pretrained_training_seeds == (3, 5, 8)
    assert config.reproducibility.deterministic_algorithms is False


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ({"AGENTSFER__PROJECT__RANDOM_SEED": "forty"}, "Invalid environment override"),
        ({"AGENTSFER__MODELS__TEXT_ONLY": "sometimes"}, "expected true or false"),
        ({"AGENTSFER__PROJECT__UNKNOWN": "x"}, "Unknown environment configuration path"),
    ],
)
def test_rejects_invalid_environment_overrides(environment: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        load_config(env=environment)


def test_missing_and_invalid_yaml_errors_are_clear(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Cannot read configuration file"):
        load_config(tmp_path / "absent.yaml")
    malformed = tmp_path / "bad.yaml"
    malformed.write_text("project: [", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid YAML"):
        load_config(malformed)
    malformed.write_text("[]", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="configuration must be a mapping"):
        load_config(malformed)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("revision: 0e9f5198e7e09f858834e544f96ec12436fdbb5e", "revision: latest", "pinned"),
        ("    - work_order", "    - invoice", "eight unique"),
        ("    train: 750", "    train: 0", "positive train"),
        (
            "    allow_for_model_selection: false",
            "    allow_for_model_selection: true",
            "Test data must remain inaccessible",
        ),
        (
            "  preserve_official_issuer_splits: true",
            "  preserve_official_issuer_splits: false",
            "must be true",
        ),
        ("  text_only: true", "  text_only: false", "only document text"),
        (
            "  validation_macro_f1_target: 0.85",
            "  validation_macro_f1_target: 1.5",
            "in \\[0, 1\\]",
        ),
        ("  log_text: false", "  log_text: true", "must not store document text"),
        ("  persist_user_text: false", "  persist_user_text: true", "must not persist"),
    ],
)
def test_rejects_policy_or_domain_violations(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    path = _copy_config(tmp_path)
    _edit(path, old, new)
    with pytest.raises(ConfigurationError, match=message):
        load_config(path, env={})


def test_rejects_unknown_yaml_keys(tmp_path: Path) -> None:
    path = _copy_config(tmp_path)
    with path.open("a", encoding="utf-8") as stream:
        stream.write("unexpected: true\n")
    with pytest.raises(ConfigurationError, match="unknown keys: unexpected"):
        load_config(path, env={})
