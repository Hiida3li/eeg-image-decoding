"""Tests for configuration loading, validation and error reporting."""

from pathlib import Path

import pytest

from eegdec.config import ConfigError, PathsConfig, ThingsEEG2Config, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
THINGS_EEG2_YAML = REPO_ROOT / "configs" / "data" / "things_eeg2.yaml"

VALID_SETTINGS = """\
subjects: [1, 8]
channels: [O1, Oz, O2]
sfreq_hz: 100
tmin_ms: -200
tmax_ms: 800
soa_ms: 200
"""


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "data.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def problems_for(path: Path) -> list[str]:
    with pytest.raises(ConfigError) as caught:
        load_config(path, ThingsEEG2Config)
    return caught.value.problems


def test_things_eeg2_config_matches_the_released_files() -> None:
    config = load_config(THINGS_EEG2_YAML, ThingsEEG2Config)
    assert config.subjects == tuple(range(1, 11))
    assert len(config.channels) == 17
    assert config.n_times == 100
    assert config.first_sample == -20


def test_onsets_of_the_released_window() -> None:
    config = load_config(THINGS_EEG2_YAML, ThingsEEG2Config)
    # The window is [-200, 800) ms. Its first sample, -200 ms, is the previous
    # image's onset; 800 ms is one sample past the last (790 ms), so no onset.
    assert config.stimulus_onsets_ms() == (-200, 0, 200, 400, 600)


@pytest.mark.parametrize(
    ("tmin_ms", "tmax_ms", "onsets"),
    [
        (-200, 800, (-200, 0, 200, 400, 600)),
        (-190, 810, (0, 200, 400, 600, 800)),  # 800 ms is now a sample
        (-200, 600, (-200, 0, 200, 400)),  # an onset at tmax_ms is left out
        (-100, 100, (0,)),
        (100, 500, (200, 400)),  # a window that starts after onset
    ],
)
def test_onsets_keep_tmin_and_drop_tmax(
    tmin_ms: int, tmax_ms: int, onsets: tuple[int, ...]
) -> None:
    config = ThingsEEG2Config(
        subjects=(1,),
        channels=("Oz",),
        sfreq_hz=100,
        tmin_ms=tmin_ms,
        tmax_ms=tmax_ms,
        soa_ms=200,
    )
    assert config.stimulus_onsets_ms() == onsets


def test_valid_settings_load(tmp_path: Path) -> None:
    config = load_config(write_yaml(tmp_path, VALID_SETTINGS), ThingsEEG2Config)
    assert config.subjects == (1, 8)
    assert config.channels == ("O1", "Oz", "O2")


def test_all_problems_are_reported_together(tmp_path: Path) -> None:
    path = write_yaml(
        tmp_path,
        "subjects: [0, 2]\nchannels: [Oz]\nsfreq: 100\n"
        "tmin_ms: -200\ntmax_ms: 800\nsoa_ms: 200\n",
    )
    problems = problems_for(path)
    assert len(problems) == 3
    assert all(p.startswith(f"error: {path}: ") for p in problems)
    assert any(
        "subjects.0" in p and "greater than or equal to 1" in p for p in problems
    )
    assert any("sfreq_hz: missing required setting" in p for p in problems)
    assert any("sfreq: unknown setting (allowed: subjects," in p for p in problems)


@pytest.mark.parametrize(
    ("replacement", "expected"),
    [
        ("subjects: [1, 8, 8]", "subjects: duplicate entries: 8"),
        ("subjects: [11]", "subjects.0: Input should be less than or equal to 10"),
        ("subjects: []", "subjects: Tuple should have at least 1 item"),
        ("channels: [O1, O1]", "channels: duplicate entries: O1"),
        ("sfreq_hz: 0", "sfreq_hz: Input should be greater than 0"),
        ("sfreq_hz: 100.5", "sfreq_hz: Input should be a valid integer"),
        ("tmin_ms: -0.2", "tmin_ms: Input should be a valid integer"),
        ("tmax_ms: -200", "tmax_ms must be greater than tmin_ms"),
        ("tmin_ms: -205", "tmin_ms must fall on samples at 100 Hz"),
        ("tmax_ms: 805", "tmax_ms must fall on samples at 100 Hz"),
        ("soa_ms: 0", "soa_ms: Input should be greater than 0"),
        ("soa_ms: 205", "soa_ms must fall on samples at 100 Hz"),
    ],
)
def test_invalid_values_are_rejected(
    tmp_path: Path, replacement: str, expected: str
) -> None:
    key = replacement.split(":")[0]
    lines = [
        replacement if line.startswith(f"{key}:") else line
        for line in VALID_SETTINGS.splitlines()
    ]
    problems = problems_for(write_yaml(tmp_path, "\n".join(lines) + "\n"))
    assert any(expected in p for p in problems), problems


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("subjects: [1, 8\n", "invalid YAML"),
        ("- 1\n- 2\n", "expected a mapping of settings"),
        ("", "expected a mapping of settings"),
    ],
)
def test_malformed_files_are_rejected(tmp_path: Path, text: str, expected: str) -> None:
    problems = problems_for(write_yaml(tmp_path, text))
    assert len(problems) == 1
    assert expected in problems[0]


def test_missing_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "absent.yaml"
    message = f"error: {path}: cannot read file (No such file or directory)"
    assert problems_for(path) == [message]


def test_paths_default_to_the_research_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    paths = PathsConfig.from_env({})
    data_root = tmp_path / "research_data" / "eeg_image_decoding"
    assert paths.data_root == data_root
    assert paths.cache_root == data_root / "cache"
    assert paths.runs_root == tmp_path / "research_runs" / "eeg_image_decoding"


def test_environment_variables_override_paths() -> None:
    paths = PathsConfig.from_env(
        {
            "EEGDEC_DATA_ROOT": "/vol/data",
            "EEGDEC_CACHE_ROOT": "/vol/cache",
            "EEGDEC_RUNS_ROOT": "/vol/runs",
        }
    )
    assert paths == PathsConfig(
        data_root=Path("/vol/data"),
        cache_root=Path("/vol/cache"),
        runs_root=Path("/vol/runs"),
    )


def test_cache_follows_an_overridden_data_root() -> None:
    paths = PathsConfig.from_env({"EEGDEC_DATA_ROOT": "/vol/data"})
    assert paths.cache_root == Path("/vol/data/cache")


def test_relative_paths_name_their_variable() -> None:
    with pytest.raises(ConfigError) as caught:
        PathsConfig.from_env({"EEGDEC_DATA_ROOT": "data", "EEGDEC_RUNS_ROOT": "runs"})
    assert caught.value.problems == [
        "error: environment: EEGDEC_DATA_ROOT: must be an absolute path",
        "error: environment: EEGDEC_CACHE_ROOT: must be an absolute path",
        "error: environment: EEGDEC_RUNS_ROOT: must be an absolute path",
    ]


def test_settings_are_immutable() -> None:
    config = load_config(THINGS_EEG2_YAML, ThingsEEG2Config)
    with pytest.raises(ValueError, match="frozen"):
        config.sfreq_hz = 250
