"""Load the preprocessed THINGS-EEG2 data of one participant and partition.

The released files are pickled dictionaries, so each file is checked against
its SHA-256 in the manifest before it is unpickled. The arrays are then checked
against the data config (shape, channel names and order, time axis), and every
mismatch is reported at once, so a file from another preprocessing release
cannot be mixed in silently.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from eegdec.config import ConfigError, ThingsEEG2Config
from eegdec.data.manifest import Manifest, sha256_file

Partition = Literal["training", "test"]

# Images and repetitions per partition, from the dataset paper (Gifford et al.,
# 2022). Module-level so tests can substitute small sizes.
PARTITION_SIZES: dict[Partition, tuple[int, int]] = {
    "training": (16540, 4),
    "test": (200, 80),
}

# The image metadata names the training partition "train".
METADATA_PREFIX: dict[Partition, str] = {"training": "train", "test": "test"}

METADATA_PATH = PurePosixPath("things_eeg2", "image_set", "image_metadata.npy")


class DataError(ConfigError):
    """Data files that do not match the manifest or the data config."""


@dataclass(frozen=True)
class EEGSplit:
    """Preprocessed EEG of one participant and partition.

    Row i of `eeg` holds every repetition of image `image_ids[i]`, which shows
    concept `concepts[i]`. The EEG is stored as float32, which halves memory
    and is ample precision for whitened EEG.
    """

    eeg: npt.NDArray[np.float32]  # images x repetitions x channels x times
    image_ids: tuple[str, ...]  # "<concept folder>/<file name>"
    concepts: tuple[str, ...]
    channels: tuple[str, ...]
    times_s: npt.NDArray[np.float64]  # seconds from image onset


def eeg_path(subject: int, partition: Partition) -> PurePosixPath:
    """Path of a participant's EEG file, relative to the data root."""
    return PurePosixPath(
        "things_eeg2",
        "preprocessed_data",
        f"sub-{subject:02d}",
        f"preprocessed_eeg_{partition}.npy",
    )


def load_things_eeg2(
    *,
    subject: int,
    partition: Partition,
    config: ThingsEEG2Config,
    data_root: Path,
    manifest: Manifest,
) -> EEGSplit:
    """Load one participant's partition, checked against manifest and config."""
    if subject not in config.subjects:
        raise DataError(
            [
                f"error: subject {subject} is not in the data config's "
                f"subjects {list(config.subjects)}"
            ]
        )
    eeg_file = eeg_path(subject, partition)
    _verify_checksums(data_root, [eeg_file, METADATA_PATH], manifest)
    record = _unpickle_dict(data_root / eeg_file)
    metadata = _unpickle_dict(data_root / METADATA_PATH)
    problems = _check_eeg(record, eeg_file, partition, config)
    problems += _check_metadata(metadata, partition)
    if problems:
        raise DataError(problems)

    prefix = METADATA_PREFIX[partition]
    concepts = tuple(str(c) for c in metadata[f"{prefix}_img_concepts"])
    files = [str(f) for f in metadata[f"{prefix}_img_files"]]
    return EEGSplit(
        eeg=np.asarray(record["preprocessed_eeg_data"], dtype=np.float32),
        image_ids=tuple(f"{c}/{f}" for c, f in zip(concepts, files, strict=True)),
        concepts=concepts,
        channels=tuple(str(name) for name in record["ch_names"]),
        times_s=np.asarray(record["times"], dtype=np.float64),
    )


def _verify_checksums(
    root: Path, relative_paths: Sequence[PurePosixPath], manifest: Manifest
) -> None:
    recorded = {record.path: record for record in manifest.files}
    problems = []
    for relative in relative_paths:
        key = str(relative)
        path = root / relative
        record = recorded.get(key)
        if record is None:
            problems.append(
                f"error: {key}: not recorded in the manifest; "
                "record it with `eegdec data manifest`"
            )
        elif not path.is_file():
            problems.append(f"error: {key}: missing under {root}")
        elif path.stat().st_size != record.size or sha256_file(path) != record.sha256:
            problems.append(
                f"error: {key}: changed since it was recorded; download it "
                "again, or record it with `eegdec data manifest` if intended"
            )
    if problems:
        raise DataError(problems)


def _unpickle_dict(path: Path) -> dict[str, Any]:
    """Open a pickled dictionary. Only called after its checksum matched."""
    content = np.load(path, allow_pickle=True)
    value = content.item() if content.dtype == object and content.ndim == 0 else None
    if not isinstance(value, dict):
        raise DataError([f"error: {path}: expected a pickled dictionary"])
    return value


def _check_eeg(
    record: dict[str, Any],
    relative: PurePosixPath,
    partition: Partition,
    config: ThingsEEG2Config,
) -> list[str]:
    where = f"error: {relative}"
    missing = sorted({"preprocessed_eeg_data", "ch_names", "times"} - record.keys())
    if missing:
        return [f"{where}: missing keys {', '.join(missing)}"]

    problems = []
    n_images, n_repetitions = PARTITION_SIZES[partition]
    shape = (n_images, n_repetitions, len(config.channels), config.n_times)
    data = np.asarray(record["preprocessed_eeg_data"])
    if data.shape != shape:
        problems.append(f"{where}: EEG shape {data.shape}, expected {shape}")
    elif not np.isfinite(data).all():
        count = int(np.size(data) - np.isfinite(data).sum())
        problems.append(f"{where}: EEG holds {count} non-finite values")

    channels = tuple(str(name) for name in record["ch_names"])
    if channels != config.channels:
        problems.append(
            f"{where}: channels {list(channels)} differ from the config's "
            f"{list(config.channels)}"
        )

    times = np.asarray(record["times"], dtype=np.float64)
    # Sample indices are whole numbers, so the expected axis is exact up to the
    # one division that turns it into seconds, the unit of the files.
    first = config.first_sample
    expected = np.arange(first, first + config.n_times) / config.sfreq_hz
    if times.shape != expected.shape or not np.allclose(times, expected, atol=1e-6):
        problems.append(
            f"{where}: time axis {_describe(times)} differs from the "
            f"config's {_describe(expected)}"
        )
    return problems


def _check_metadata(metadata: dict[str, Any], partition: Partition) -> list[str]:
    prefix = METADATA_PREFIX[partition]
    n_images = PARTITION_SIZES[partition][0]
    problems = []
    for key in (f"{prefix}_img_concepts", f"{prefix}_img_files"):
        if key not in metadata:
            problems.append(f"error: {METADATA_PATH}: missing key {key}")
        elif len(metadata[key]) != n_images:
            problems.append(
                f"error: {METADATA_PATH}: {key} has {len(metadata[key])} "
                f"entries, expected {n_images}"
            )
    return problems


def _describe(times: npt.NDArray[np.float64]) -> str:
    if times.size == 0:
        return "with no points"
    return f"of {times.size} points from {times[0]:g} to {times[-1]:g} s"
