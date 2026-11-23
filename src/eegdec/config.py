"""Validated configuration: where files live and which data to load.

Settings come from YAML files checked against frozen pydantic models. Unknown
keys are errors, so a misspelled setting stops the run instead of being
silently ignored, and every problem in a file is reported at once. Paths differ
between machines, so they come from environment variables rather than from the
YAML files, which then stay identical on every machine.
"""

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

    Times are whole milliseconds from the onset of the trial's image, so window
    and onset arithmetic is exact. The window [tmin_ms, tmax_ms) is half-open:
    it starts at tmin_ms and its last sample lies one sample before tmax_ms.
    Images followed each other every `soa_ms` (stimulus onset asynchrony).
    """

    subjects: tuple[Annotated[int, Field(ge=1, le=THINGS_EEG2_SUBJECTS)], ...] = Field(
        min_length=1
    )
    channels: tuple[str, ...] = Field(min_length=1)
    sfreq_hz: int = Field(gt=0)
    tmin_ms: int
    tmax_ms: int
    soa_ms: int = Field(gt=0)

    @field_validator("subjects", "channels")
    @classmethod
    def _must_be_unique(cls, values: tuple[Any, ...]) -> tuple[Any, ...]:
        duplicates = sorted({str(v) for v in values if values.count(v) > 1})
        if duplicates:
            raise ValueError(f"duplicate entries: {', '.join(duplicates)}")
        return values

    @model_validator(mode="after")
    def _times_must_fall_on_samples(self) -> Self:
        if self.tmax_ms <= self.tmin_ms:
            raise ValueError("tmax_ms must be greater than tmin_ms")
        # A time falls on a sample when time_ms * sfreq_hz / 1000 is whole. With
        # the window edges and the onset interval on samples, every image onset
        # inside the window is a sample too.
        off_grid = [
            name
            for name in ("tmin_ms", "tmax_ms", "soa_ms")
            if getattr(self, name) * self.sfreq_hz % 1000
        ]
        if off_grid:
            raise ValueError(
                f"{', '.join(off_grid)} must fall on samples at {self.sfreq_hz} Hz: "
                "milliseconds * sfreq_hz must be a multiple of 1000"
            )
        return self

    @property
    def first_sample(self) -> int:
        """Index of the window's first sample, counted from image onset."""
        return self.tmin_ms * self.sfreq_hz // 1000

    @property
    def n_times(self) -> int:
        """Number of time points per trial."""
        return (self.tmax_ms - self.tmin_ms) * self.sfreq_hz // 1000

    def stimulus_onsets_ms(self) -> tuple[int, ...]:
        """Image onsets that are samples of the window, in milliseconds.

        The trial's own image starts at 0; the images shown before and after it
        start at whole multiples of `soa_ms`. Like the window, `range` stops
        before tmax_ms, so an onset at the window's open end is left out: it
        would lie one sample past the last.
        """
        first = self.tmin_ms + (-self.tmin_ms) % self.soa_ms
        return tuple(range(first, self.tmax_ms, self.soa_ms))


def yaml_loader(
    with_libyaml: bool = yaml.__with_libyaml__,
) -> type[yaml.SafeLoader] | type[yaml.CSafeLoader]:
    """PyYAML's safe loader, on libyaml's C parser when PyYAML was built with it.

    Both build the same plain Python values; the C parser reads the 3 MB
    dataset lock about six times faster than PyYAML's own parser.
    """
    return yaml.CSafeLoader if with_libyaml else yaml.SafeLoader


def load_config[M: BaseModel](path: Path, schema: type[M]) -> M:
    """Read a YAML file and validate it, reporting every problem at once."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(
            [f"error: {path}: cannot read file ({exc.strerror})"]
        ) from exc
    try:
        data = yaml.load(text, Loader=yaml_loader())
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
