"""Checksum manifest of the dataset files under the data root.

Downloads are large and come from external sites, so the manifest records each
file's relative path, size and SHA-256. Verifying against it proves that the
files behind a result are exactly the recorded ones, and every missing, changed
or unexpected file is reported at once.
"""

import hashlib
from collections import Counter
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

import yaml
from pydantic import Field, field_validator

from eegdec.config import FrozenConfig

MANIFEST_HEADER = """\
# Checksums of the dataset files under the data root (EEGDEC_DATA_ROOT).
# Written by `eegdec data manifest`; checked by `eegdec data verify`.
"""


class FileRecord(FrozenConfig):
    """One data file: path relative to the data root, size and SHA-256."""

    path: str
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("path")
    @classmethod
    def _must_be_relative(cls, path: str) -> str:
        pure = PurePosixPath(path)
        if pure.is_absolute() or ".." in pure.parts or str(pure) != path:
            raise ValueError("must be a normalized path relative to the data root")
        return path


class Manifest(FrozenConfig):
    """All recorded data files, sorted by path."""

    files: tuple[FileRecord, ...]

    @field_validator("files")
    @classmethod
    def _paths_must_be_unique(
        cls, files: tuple[FileRecord, ...]
    ) -> tuple[FileRecord, ...]:
        # One pass over the paths: the lock holds one record per image, and
        # comparing every path with every other would take seconds.
        counts = Counter(record.path for record in files)
        duplicates = sorted(path for path, count in counts.items() if count > 1)
        if duplicates:
            raise ValueError(f"duplicate paths: {', '.join(duplicates)}")
        return files


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Hash a file in chunks, so large files never sit in memory at once."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def data_files(root: Path, exclude: Iterable[Path] = ()) -> list[PurePosixPath]:
    """List data files under `root` as sorted relative paths.

    Hidden files (such as macOS `.DS_Store`) and the excluded folders (such as
    a cache inside the data root) change on their own, so they are skipped.
    """
    excluded = [path.resolve() for path in exclude]
    found = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if any(path.resolve().is_relative_to(folder) for folder in excluded):
            continue
        if path.is_file():
            found.append(PurePosixPath(relative.as_posix()))
    return sorted(found)


def build_manifest(root: Path, exclude: Iterable[Path] = ()) -> Manifest:
    """Record the size and SHA-256 of every data file under `root`."""
    records = []
    for relative in data_files(root, exclude):
        path = root / relative
        records.append(
            FileRecord(
                path=str(relative), size=path.stat().st_size, sha256=sha256_file(path)
            )
        )
    return Manifest(files=tuple(records))


def write_manifest(manifest: Manifest, path: Path) -> None:
    """Write the manifest as YAML in a stable order, so diffs stay readable."""
    body = yaml.safe_dump(manifest.model_dump(mode="json"), sort_keys=False, width=1000)
    path.write_text(MANIFEST_HEADER + body, encoding="utf-8")


def verify_files(
    root: Path, manifest: Manifest, exclude: Iterable[Path] = ()
) -> list[str]:
    """Compare the files under `root` with the manifest; return every problem."""
    problems = []
    recorded = {record.path: record for record in manifest.files}
    present = {str(p) for p in data_files(root, exclude)}
    for record in manifest.files:
        path = root / record.path
        if record.path not in present:
            problems.append(f"error: {record.path}: missing")
        elif (size := path.stat().st_size) != record.size:
            problems.append(
                f"error: {record.path}: changed "
                f"(size {size} bytes, recorded {record.size})"
            )
        elif sha256_file(path) != record.sha256:
            problems.append(f"error: {record.path}: changed (SHA-256 differs)")
    for unexpected in sorted(present - recorded.keys()):
        problems.append(f"error: {unexpected}: not in the manifest")
    return problems
