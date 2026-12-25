"""Typed settings for the whole project.

Tunables live in ``configs/*.yaml``; secrets live in ``.env``. Nothing else in
the codebase hardcodes a path, model name, batch size or threshold.

    from distillgate.config import get_settings

    settings = get_settings()
    settings.router.learning_rate

Where a value comes from, highest priority first:

1. arguments passed to ``Settings(...)``
2. environment variables -- nested with a double underscore,
   e.g. ``ROUTER__LEARNING_RATE=1e-5``
3. ``.env`` in the repo root
4. ``configs/*.yaml``

Each YAML file holds one top-level key named after its section (``router:``,
``retrieval:`` ...). Set ``DISTILLGATE_CONFIG_DIR`` to load a different
directory, which is how the tests swap in their own files.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

# src/distillgate/config/settings.py -> the repo root is three levels up.
REPO_ROOT = Path(__file__).resolve().parents[3]

CONFIG_DIR_ENV = "DISTILLGATE_CONFIG_DIR"
YAML_FILES = ("paths.yaml", "data.yaml", "retrieval.yaml", "router.yaml", "serving.yaml")


def config_dir() -> Path:
    """The directory the YAML files are read from."""
    override = os.environ.get(CONFIG_DIR_ENV)
    return Path(override) if override else REPO_ROOT / "configs"


def _anchor_to_repo(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


# A path that may be written relative to the repo root in YAML. Without the
# anchor, "data/raw/docs.jsonl" would mean a different file depending on the
# directory a script was started from.
RepoPath = Annotated[Path, AfterValidator(_anchor_to_repo)]


class Section(BaseModel):
    """Base for every config section.

    extra="forbid" turns a typo in a YAML key into an error instead of a
    silently ignored line. frozen=True stops code from mutating config at
    runtime. No field has a default, so a missing key fails loudly too.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class PathsConfig(Section):
    raw_docs: RepoPath
    chunks: RepoPath
    chunks_embedded: RepoPath
    world_brief: RepoPath
    router_examples: RepoPath
    splits_dir: RepoPath


class GenerationConfig(Section):
    model: str = Field(min_length=1)
    min_words: int = Field(gt=0)
    max_words: int = Field(gt=0)
    max_docs_per_call: int = Field(gt=0)
    max_completion_tokens: int = Field(gt=0)

    @model_validator(mode="after")
    def _min_not_above_max(self) -> Self:
        if self.min_words > self.max_words:
            raise ValueError("min_words must not exceed max_words")
        return self


class ChunkingConfig(Section):
    max_words: int = Field(gt=0)
    min_total_chunks: int = Field(ge=0)


class RouterExamplesConfig(Section):
    model: str = Field(min_length=1)
    target_per_class: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    temperature: float = Field(ge=0, le=2)
    max_batches: int = Field(gt=0)


class SplitConfig(Section):
    train: float = Field(gt=0, lt=1)
    val: float = Field(gt=0, lt=1)
    test: float = Field(gt=0, lt=1)
    seed: int

    @model_validator(mode="after")
    def _fractions_sum_to_one(self) -> Self:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"train + val + test must equal 1.0, got {total}")
        return self


class DataConfig(Section):
    generation: GenerationConfig
    chunking: ChunkingConfig
    router_examples: RouterExamplesConfig
    split: SplitConfig


class RetrievalConfig(Section):
    embedding_model: str = Field(min_length=1)
    embedding_dim: int = Field(gt=0)
    embed_batch_size: int = Field(gt=0)
    top_k: int = Field(gt=0)


class RouterConfig(Section):
    model_id: str = Field(min_length=1)
    output_dir: RepoPath
    max_seq_len: int = Field(gt=0)
    labels: list[str] = Field(min_length=2)

    learning_rate: float = Field(gt=0)
    train_batch_size: int = Field(gt=0)
    eval_batch_size: int = Field(gt=0)
    epochs: int = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_steps: int = Field(ge=0)
    save_total_limit: int = Field(gt=0)
    seed: int

    @model_validator(mode="after")
    def _labels_are_unique(self) -> Self:
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must be unique")
        return self


class ServingConfig(Section):
    router_checkpoint: RepoPath
    chat_model: str = Field(min_length=1)
    max_query_tokens: int = Field(gt=0)
    default_k: int = Field(gt=0)
    retrieval_class: str = Field(min_length=1)


class _StrictYamlSource(YamlConfigSettingsSource):
    """YAML source that rejects top-level keys Settings does not define.

    Settings itself uses extra="ignore", because .env is shared with other
    tools and may hold keys that are none of our business. That would also let
    a misspelt section name in YAML pass unnoticed, so it is checked here.
    """

    def __init__(self, settings_cls: type[BaseSettings], yaml_file: list[Path]) -> None:
        super().__init__(settings_cls, yaml_file=yaml_file)
        unknown = sorted(set(self.yaml_data) - set(settings_cls.model_fields))
        if unknown:
            raise ValueError(f"unknown top-level key(s) in {config_dir()}: {unknown}")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
        frozen=True,
    )

    paths: PathsConfig
    data: DataConfig
    retrieval: RetrievalConfig
    router: RouterConfig
    serving: ServingConfig

    # Secrets. Optional so that code which needs neither (chunking, the config
    # tests, CI) runs without a .env. Read them through the require_* methods.
    database_url: SecretStr | None = None
    openai_api_key: SecretStr | None = None

    @model_validator(mode="after")
    def _retrieval_class_is_a_label(self) -> Self:
        if self.serving.retrieval_class not in self.router.labels:
            raise ValueError(
                f"serving.retrieval_class {self.serving.retrieval_class!r} "
                f"is not one of router.labels {self.router.labels}"
            )
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # BaseSettings does not read YAML unless a YAML source is returned
        # here. Order is priority: earlier sources win.
        yaml_files = [config_dir() / name for name in YAML_FILES]
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _StrictYamlSource(settings_cls, yaml_files),
        )

    def require_database_url(self) -> str:
        if self.database_url is None:
            raise RuntimeError("DATABASE_URL is not set. Add it to .env or export it.")
        return self.database_url.get_secret_value()

    def require_openai_api_key(self) -> str:
        if self.openai_api_key is None:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env or export it.")
        return self.openai_api_key.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process. Tests call get_settings.cache_clear()."""
    return Settings()
