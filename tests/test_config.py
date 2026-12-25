"""The config system: YAML in, typed settings out, mistakes rejected."""

import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from distillgate.config import REPO_ROOT, get_settings
from distillgate.config.settings import CONFIG_DIR_ENV

Edit = Callable[[dict[str, Any]], None]


@pytest.fixture(autouse=True)
def fresh_settings() -> Iterator[None]:
    """get_settings() is cached, so clear it around every test."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def config_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str, Edit], None]:
    """Point the loader at a private copy of configs/ and return an editor for it.

    Usage: config_copy("router.yaml", lambda doc: doc["router"].update(epochs=1))
    """
    target = tmp_path / "configs"
    shutil.copytree(REPO_ROOT / "configs", target)
    monkeypatch.setenv(CONFIG_DIR_ENV, str(target))

    def edit(filename: str, change: Edit) -> None:
        path = target / filename
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        change(doc)
        path.write_text(yaml.safe_dump(doc), encoding="utf-8")

    return edit


def test_repo_configs_load() -> None:
    settings = get_settings()

    assert len(settings.router.labels) >= 2
    assert settings.serving.retrieval_class in settings.router.labels
    assert settings.retrieval.embedding_dim > 0


def test_relative_paths_are_anchored_to_repo_root() -> None:
    settings = get_settings()

    assert settings.paths.raw_docs.is_absolute()
    assert settings.paths.raw_docs.is_relative_to(REPO_ROOT)
    assert settings.router.output_dir.is_absolute()


def test_changing_yaml_changes_the_setting(config_copy: Callable[[str, Edit], None]) -> None:
    """P1.2's done-when: edit configs/router.yaml, behaviour changes, no code edit."""
    before = get_settings().router.max_seq_len
    get_settings.cache_clear()

    config_copy("router.yaml", lambda doc: doc["router"].update(max_seq_len=before + 1))

    assert get_settings().router.max_seq_len == before + 1


def test_env_var_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROUTER__EPOCHS", "99")

    assert get_settings().router.epochs == 99


def test_misspelt_key_is_rejected(config_copy: Callable[[str, Edit], None]) -> None:
    config_copy("router.yaml", lambda doc: doc["router"].update(learning_rat=0.1))

    with pytest.raises(ValidationError, match="learning_rat"):
        get_settings()


def test_missing_key_is_rejected(config_copy: Callable[[str, Edit], None]) -> None:
    config_copy("router.yaml", lambda doc: doc["router"].pop("learning_rate"))

    with pytest.raises(ValidationError, match="learning_rate"):
        get_settings()


def test_unknown_section_is_rejected(config_copy: Callable[[str, Edit], None]) -> None:
    config_copy("router.yaml", lambda doc: doc.update(inference={"batch_size": 32}))

    with pytest.raises(ValueError, match="inference"):
        get_settings()


def test_out_of_range_value_is_rejected(config_copy: Callable[[str, Edit], None]) -> None:
    config_copy("router.yaml", lambda doc: doc["router"].update(learning_rate=-1))

    with pytest.raises(ValidationError, match="learning_rate"):
        get_settings()


def test_split_fractions_must_sum_to_one(config_copy: Callable[[str, Edit], None]) -> None:
    config_copy("data.yaml", lambda doc: doc["data"]["split"].update(train=0.9))

    with pytest.raises(ValidationError, match="must equal 1.0"):
        get_settings()


def test_retrieval_class_must_be_a_router_label(
    config_copy: Callable[[str, Edit], None],
) -> None:
    config_copy("serving.yaml", lambda doc: doc["serving"].update(retrieval_class="nope"))

    with pytest.raises(ValidationError, match="not one of router.labels"):
        get_settings()
