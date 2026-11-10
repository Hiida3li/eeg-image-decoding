"""Validated configuration: where files live and which data to load.

Settings come from YAML files checked against frozen pydantic models. Unknown
keys are errors, so a misspelled setting stops the run instead of being
silently ignored, and every problem in a file is reported at once. Paths differ
between machines, so they come from environment variables rather than from the
YAML files, which then stay identical on every machine.
"""

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

THINGS_EEG2_SUBJECTS = 10

PATH_VARIABLES = {
    "data_root": "EEGDEC_DATA_ROOT",
    "cache_root": "EEGDEC_CACHE_ROOT",
    "runs_root": "EEGDEC_RUNS_ROOT",
}


class ConfigError(Exception):
    """Invalid configuration; `problems` holds one `error:` line per problem."""

    def __init__(self, problems: list[str]) -> None:
        """Keep the problems as a list and join them into the message."""
        super().__init__("\n".join(problems))
        self.problems = problems


class FrozenConfig(BaseModel):
    """Base for all settings: immutable, and unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(FrozenConfig):
    """Where data, caches and runs live on this machine, outside the repository."""

    data_root: Path
    cache_root: Path
    runs_root: Path

    @field_validator("data_root", "cache_root", "runs_root")
    @classmethod
    def _must_be_absolute(cls, path: Path) -> Path:
        if not path.is_absolute():
            raise ValueError("must be an absolute path")
        return path

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Self:
        """Build paths from EEGDEC_* variables, with the project defaults.

        The cache defaults to `cache/` inside the data root, so moving the data
        root moves the cache with it.
        """
        env = os.environ if environ is None else environ
        home = Path.home()
        data_root = _env_path(
            env, "data_root", home / "research_data" / "eeg_image_decoding"
        )
        values = {
            "data_root": data_root,
            "cache_root": _env_path(env, "cache_root", data_root / "cache"),
            "runs_root": _env_path(
                env, "runs_root", home / "research_runs" / "eeg_image_decoding"
            ),
        }
        try:
            return cls.model_validate(values)
        except ValidationError as exc:
            raise ConfigError(
                _problems(exc, "environment", cls, names=PATH_VARIABLES)
            ) from exc


class ThingsEEG2Config(FrozenConfig):
    """Which THINGS-EEG2 subjects to load and the layout their files must have.

    The time window is [tmin_s, tmax_s) in seconds relative to image onset.
    """

    subjects: tuple[Annotated[int, Field(ge=1, le=THINGS_EEG2_SUBJECTS)], ...] = Field(
        min_length=1
    )
    channels: tuple[str, ...] = Field(min_length=1)
    sfreq_hz: float = Field(gt=0)
    tmin_s: float
    tmax_s: float

    @field_validator("subjects", "channels")
    @classmethod
    def _must_be_unique(cls, values: tuple[Any, ...]) -> tuple[Any, ...]:
        duplicates = sorted({str(v) for v in values if values.count(v) > 1})
        if duplicates:
            raise ValueError(f"duplicate entries: {', '.join(duplicates)}")
        return values

    @model_validator(mode="after")
    def _window_must_hold_whole_samples(self) -> Self:
        if self.tmax_s <= self.tmin_s:
            raise ValueError("tmax_s must be greater than tmin_s")
        samples = (self.tmax_s - self.tmin_s) * self.sfreq_hz
        if not math.isclose(samples, round(samples), abs_tol=1e-6):
            raise ValueError(
                f"the window holds {samples:g} samples at sfreq_hz; "
                "(tmax_s - tmin_s) * sfreq_hz must be a whole number"
            )
        return self

    @property
    def n_times(self) -> int:
        """Number of time points per trial."""
        return round((self.tmax_s - self.tmin_s) * self.sfreq_hz)


def load_config[M: BaseModel](path: Path, schema: type[M]) -> M:
    """Read a YAML file and validate it, reporting every problem at once."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(
            [f"error: {path}: cannot read file ({exc.strerror})"]
        ) from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError([f"error: {path}: invalid YAML: {exc}"]) from exc
    if not isinstance(data, dict):
        raise ConfigError([f"error: {path}: expected a mapping of settings"])
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_problems(exc, str(path), schema)) from exc


def _env_path(env: Mapping[str, str], field: str, default: Path) -> Path:
    value = env.get(PATH_VARIABLES[field])
    return default if value is None else Path(value).expanduser()


def _problems(
    error: ValidationError,
    source: str,
    schema: type[BaseModel],
    names: Mapping[str, str] | None = None,
) -> list[str]:
    """Turn pydantic's errors into `error: <source>: <setting>: <fix>` lines."""
    problems = []
    for item in error.errors():
        setting = ".".join(str(part) for part in item["loc"])
        if names is not None:
            setting = names.get(setting, setting)
        if item["type"] == "extra_forbidden":
            allowed = ", ".join(schema.model_fields)
            message = f"unknown setting (allowed: {allowed})"
        elif item["type"] == "missing":
            message = "missing required setting"
        elif item["type"] == "value_error":
            message = str(item.get("ctx", {}).get("error", item["msg"]))
        else:
            message = item["msg"]
        where = f"{source}: {setting}" if setting else source
        problems.append(f"error: {where}: {message}")
    return problems
