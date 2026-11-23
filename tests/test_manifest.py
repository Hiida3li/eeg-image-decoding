"""Tests for the dataset checksum manifest and the `eegdec data` commands."""

import hashlib
from pathlib import Path

import pytest
import yaml

from eegdec.cli import main
from eegdec.config import ConfigError, load_config
from eegdec.data.manifest import (
    Manifest,
    build_manifest,
    data_files,
    sha256_file,
    verify_files,
    write_manifest,
)


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    (root / "things_eeg2" / "sub-01").mkdir(parents=True)
    (root / "things_eeg2" / "sub-01" / "train.npy").write_bytes(b"train" * 100)
    (root / "things_eeg2" / "sub-01" / "test.npy").write_bytes(b"test" * 10)
    (root / "readme.txt").write_text("THINGS-EEG2\n", encoding="utf-8")
    (root / ".DS_Store").write_bytes(b"finder")
    (root / "cache").mkdir()
    (root / "cache" / "clip.npy").write_bytes(b"cached")
    return root


def test_sha256_file_matches_hashlib_across_chunks(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    content = bytes(range(256)) * 50
    path.write_bytes(content)
    assert sha256_file(path, chunk_size=7) == hashlib.sha256(content).hexdigest()


def test_data_files_are_sorted_and_skip_hidden_and_cache(data_root: Path) -> None:
    files = data_files(data_root, exclude=[data_root / "cache"])
    assert [str(p) for p in files] == [
        "readme.txt",
        "things_eeg2/sub-01/test.npy",
        "things_eeg2/sub-01/train.npy",
    ]


def test_manifest_round_trips_through_yaml(data_root: Path, tmp_path: Path) -> None:
    manifest = build_manifest(data_root, exclude=[data_root / "cache"])
    path = tmp_path / "datasets.lock.yaml"
    write_manifest(manifest, path)
    assert load_config(path, Manifest) == manifest
    assert manifest.files[2].size == 500


def test_manifest_is_written_identically_twice(data_root: Path, tmp_path: Path) -> None:
    first, second = tmp_path / "first.yaml", tmp_path / "second.yaml"
    write_manifest(build_manifest(data_root), first)
    write_manifest(build_manifest(data_root), second)
    assert first.read_bytes() == second.read_bytes()


def test_unchanged_files_verify_cleanly(data_root: Path) -> None:
    manifest = build_manifest(data_root, exclude=[data_root / "cache"])
    (data_root / "cache" / "new.npy").write_bytes(b"cache changes on its own")
    assert verify_files(data_root, manifest, exclude=[data_root / "cache"]) == []


def test_every_problem_is_reported_together(data_root: Path) -> None:
    manifest = build_manifest(data_root, exclude=[data_root / "cache"])
    sub = data_root / "things_eeg2" / "sub-01"
    (sub / "test.npy").unlink()
    (sub / "train.npy").write_bytes(b"TRAIN" * 100)
    (data_root / "readme.txt").write_text("edited\n", encoding="utf-8")
    (sub / "extra.npy").write_bytes(b"extra")
    assert verify_files(data_root, manifest, exclude=[data_root / "cache"]) == [
        "error: readme.txt: changed (size 7 bytes, recorded 12)",
        "error: things_eeg2/sub-01/test.npy: missing",
        "error: things_eeg2/sub-01/train.npy: changed (SHA-256 differs)",
        "error: things_eeg2/sub-01/extra.npy: not in the manifest",
    ]


GOOD_RECORD = {"path": "a.npy", "size": 1, "sha256": "0" * 64}


@pytest.mark.parametrize(
    ("records", "expected"),
    [
        ([GOOD_RECORD | {"path": "/abs/a.npy"}], "files.0.path: must be a normalized"),
        ([GOOD_RECORD | {"path": "../a.npy"}], "files.0.path: must be a normalized"),
        ([GOOD_RECORD | {"path": "sub/./a.npy"}], "files.0.path: must be a normalized"),
        ([GOOD_RECORD | {"size": -1}], "files.0.size: Input should be greater than"),
        ([GOOD_RECORD | {"sha256": "abc"}], "files.0.sha256: String should match"),
        ([GOOD_RECORD, GOOD_RECORD], "files: duplicate paths: a.npy"),
    ],
)
def test_invalid_manifests_are_rejected(
    tmp_path: Path, records: list[dict[str, object]], expected: str
) -> None:
    path = tmp_path / "datasets.lock.yaml"
    path.write_text(yaml.safe_dump({"files": records}), encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        load_config(path, Manifest)
    assert any(expected in problem for problem in caught.value.problems), (
        caught.value.problems
    )


def test_each_duplicate_path_is_named_once_in_order(tmp_path: Path) -> None:
    path = tmp_path / "datasets.lock.yaml"
    records = [GOOD_RECORD | {"path": p} for p in ("b", "a", "c", "b", "a", "b")]
    path.write_text(yaml.safe_dump({"files": records}), encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        load_config(path, Manifest)
    assert caught.value.problems == [f"error: {path}: files: duplicate paths: a, b"]


def test_cli_records_then_verifies(
    data_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(data_root))
    lock = tmp_path / "datasets.lock.yaml"
    assert main(["data", "manifest", "--manifest", str(lock)]) == 0
    assert f"wrote {lock}: 3 files" in capsys.readouterr().out
    assert main(["data", "verify", "--manifest", str(lock)]) == 0
    assert capsys.readouterr().out.startswith(f"ok: 3 files, 0.00 GiB match {lock}")


def test_cli_verify_reports_changes_and_fails(
    data_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(data_root))
    lock = tmp_path / "datasets.lock.yaml"
    main(["data", "manifest", "--manifest", str(lock)])
    (data_root / "readme.txt").unlink()
    assert main(["data", "verify", "--manifest", str(lock)]) == 1
    assert capsys.readouterr().err == "error: readme.txt: missing\n"


def test_cli_reports_a_missing_data_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(tmp_path / "absent"))
    assert main(["data", "verify"]) == 1
    assert "does not exist; create it and download the data" in capsys.readouterr().err


def test_cli_refuses_to_write_an_empty_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(tmp_path / "empty"))
    lock = tmp_path / "datasets.lock.yaml"
    assert main(["data", "manifest", "--manifest", str(lock)]) == 1
    assert "no data files found" in capsys.readouterr().err
    assert not lock.exists()
