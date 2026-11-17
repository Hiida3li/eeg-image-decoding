"""Tests for the THINGS-EEG2 loader on small synthetic files."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eegdec.config import ThingsEEG2Config
from eegdec.data import things_eeg2
from eegdec.data.manifest import Manifest, build_manifest
from eegdec.data.things_eeg2 import (
    METADATA_PATH,
    DataError,
    EEGSplit,
    Partition,
    eeg_path,
    load_things_eeg2,
)

CONFIG = ThingsEEG2Config(
    subjects=(1, 8),
    channels=("O1", "Oz", "O2"),
    sfreq_hz=100,
    tmin_ms=-200,
    tmax_ms=800,
    soa_ms=200,
)
# Tiny stand-ins for the released sizes (16,540 x 4 and 200 x 80).
SMALL_SIZES: dict[Partition, tuple[int, int]] = {"training": (6, 4), "test": (2, 80)}
TIMES = -0.2 + np.arange(100) / 100


@pytest.fixture(autouse=True)
def small_partitions(monkeypatch: pytest.MonkeyPatch) -> None:
    for partition, size in SMALL_SIZES.items():
        monkeypatch.setitem(things_eeg2.PARTITION_SIZES, partition, size)


def eeg_record(partition: Partition, **changes: Any) -> dict[str, Any]:
    n_images, n_repetitions = SMALL_SIZES[partition]
    rng = np.random.default_rng(0)
    record = {
        "preprocessed_eeg_data": rng.standard_normal((n_images, n_repetitions, 3, 100)),
        "ch_names": ["O1", "Oz", "O2"],
        "times": TIMES.copy(),
    }
    return record | changes


def metadata(**changes: Any) -> dict[str, Any]:
    return {
        "train_img_concepts": ["00001_aardvark"] * 2
        + ["00002_abacus"] * 2
        + ["00003_accordion"] * 2,
        "train_img_files": [
            "aardvark_01b.jpg",
            "aardvark_02s.jpg",
            "abacus_01b.jpg",
            "abacus_02s.jpg",
            "accordion_01b.jpg",
            "accordion_02s.jpg",
        ],
        "test_img_concepts": ["00001_aircraft_carrier", "00002_antelope"],
        "test_img_files": ["aircraft_carrier_06s.jpg", "antelope_01b.jpg"],
    } | changes


def save_pickle(path: Path, value: object) -> None:
    """Save `value` as the released files do: a pickled 0-d object array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.array(value, dtype=object), allow_pickle=True)


def write_dataset(
    root: Path,
    training: dict[str, Any] | None = None,
    image_metadata: dict[str, Any] | None = None,
) -> Manifest:
    """Write subject 1's files and return their manifest."""
    records: dict[Partition, dict[str, Any]] = {
        "training": eeg_record("training") if training is None else training,
        "test": eeg_record("test"),
    }
    for partition, record in records.items():
        save_pickle(root / eeg_path(1, partition), record)
    save_pickle(
        root / METADATA_PATH, metadata() if image_metadata is None else image_metadata
    )
    return build_manifest(root)


def load(root: Path, manifest: Manifest, partition: Partition = "training") -> EEGSplit:
    return load_things_eeg2(
        subject=1, partition=partition, config=CONFIG, data_root=root, manifest=manifest
    )


def problems_when_loading(
    root: Path, manifest: Manifest, subject: int = 1
) -> list[str]:
    with pytest.raises(DataError) as caught:
        load_things_eeg2(
            subject=subject,
            partition="training",
            config=CONFIG,
            data_root=root,
            manifest=manifest,
        )
    return caught.value.problems


@pytest.mark.parametrize("partition", ["training", "test"])
def test_loads_a_partition(tmp_path: Path, partition: Partition) -> None:
    split = load(tmp_path, write_dataset(tmp_path), partition)
    n_images, n_repetitions = SMALL_SIZES[partition]
    assert split.eeg.shape == (n_images, n_repetitions, 3, 100)
    assert split.eeg.dtype == np.float32
    assert len(split.image_ids) == n_images
    assert split.channels == ("O1", "Oz", "O2")
    np.testing.assert_allclose(split.times_s, TIMES)


def test_rows_match_their_images(tmp_path: Path) -> None:
    training = load(tmp_path, write_dataset(tmp_path))
    test = load(tmp_path, write_dataset(tmp_path), "test")
    assert training.image_ids[2] == "00002_abacus/abacus_01b.jpg"
    assert training.concepts[2] == "00002_abacus"
    assert test.image_ids == (
        "00001_aircraft_carrier/aircraft_carrier_06s.jpg",
        "00002_antelope/antelope_01b.jpg",
    )


def test_values_are_kept(tmp_path: Path) -> None:
    split = load(tmp_path, write_dataset(tmp_path))
    expected = eeg_record("training")["preprocessed_eeg_data"].astype(np.float32)
    np.testing.assert_array_equal(split.eeg, expected)


def test_changed_file_is_never_unpickled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = write_dataset(tmp_path)
    changed = eeg_record("training", times=TIMES + 1)
    save_pickle(tmp_path / eeg_path(1, "training"), changed)

    def fail_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("np.load called before the checksum matched")

    monkeypatch.setattr(np, "load", fail_load)
    problems = problems_when_loading(tmp_path, manifest)
    assert problems == [
        "error: things_eeg2/preprocessed_data/sub-01/preprocessed_eeg_training.npy: "
        "changed since it was recorded; download it again, or record it with "
        "`eegdec data manifest` if intended"
    ]


def test_unrecorded_and_missing_files_are_reported(tmp_path: Path) -> None:
    manifest = write_dataset(tmp_path)
    without_metadata = Manifest(
        files=tuple(r for r in manifest.files if r.path != str(METADATA_PATH))
    )
    (tmp_path / eeg_path(1, "training")).unlink()
    problems = problems_when_loading(tmp_path, without_metadata)
    assert len(problems) == 2
    assert problems[0].endswith(f"missing under {tmp_path}")
    assert "image_metadata.npy: not recorded in the manifest" in problems[1]


def test_layout_mismatches_are_reported_together(tmp_path: Path) -> None:
    training = eeg_record("training", ch_names=["Oz", "O1", "O2"], times=TIMES + 0.1)
    image_metadata = metadata(train_img_files=["aardvark_01b.jpg"])
    problems = problems_when_loading(
        tmp_path, write_dataset(tmp_path, training, image_metadata)
    )
    assert len(problems) == 3
    assert (
        "channels ['Oz', 'O1', 'O2'] differ from the config's ['O1', 'Oz', 'O2']"
        in problems[0]
    )
    assert "time axis of 100 points from -0.1 to 0.89 s differs" in problems[1]
    assert "train_img_files has 1 entries, expected 6" in problems[2]


def test_wrong_shape_is_rejected(tmp_path: Path) -> None:
    training = eeg_record("training", preprocessed_eeg_data=np.zeros((6, 2, 3, 100)))
    problems = problems_when_loading(tmp_path, write_dataset(tmp_path, training))
    assert problems == [
        "error: things_eeg2/preprocessed_data/sub-01/preprocessed_eeg_training.npy: "
        "EEG shape (6, 2, 3, 100), expected (6, 4, 3, 100)"
    ]


def test_non_finite_values_are_rejected(tmp_path: Path) -> None:
    data = eeg_record("training")["preprocessed_eeg_data"]
    data[0, 0, 0, :2] = [np.nan, np.inf]
    training = eeg_record("training", preprocessed_eeg_data=data)
    problems = problems_when_loading(tmp_path, write_dataset(tmp_path, training))
    assert len(problems) == 1
    assert problems[0].endswith("EEG holds 2 non-finite values")


def test_missing_keys_are_rejected(tmp_path: Path) -> None:
    training = eeg_record("training")
    del training["times"]
    problems = problems_when_loading(tmp_path, write_dataset(tmp_path, training))
    assert problems[0].endswith("missing keys times")


def test_a_plain_array_is_rejected(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    np.save(tmp_path / eeg_path(1, "training"), np.zeros(3))
    problems = problems_when_loading(tmp_path, build_manifest(tmp_path))
    assert problems[0].endswith("expected a pickled dictionary")


def test_subjects_outside_the_config_are_rejected(tmp_path: Path) -> None:
    problems = problems_when_loading(tmp_path, write_dataset(tmp_path), subject=3)
    assert problems == ["error: subject 3 is not in the data config's subjects [1, 8]"]
