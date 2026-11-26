"""Tests for the Modal data download and the nearest-neighbor check.

OSF is replaced by a dictionary of URLs, so the tests run offline; the real
download only happens on Modal.
"""

import hashlib
import io
import json
import zipfile
from contextlib import AbstractContextManager
from pathlib import Path, PurePosixPath
from typing import IO

import numpy as np
import pytest

from eegdec import cloud
from eegdec.cloud import (
    OSF_API,
    Source,
    fetch_things_eeg2,
    same_concept_neighbors,
    source_of,
)
from eegdec.data.manifest import Manifest, build_manifest, verify_files
from eegdec.data.things_eeg2 import DataError

# Files as recorded under the data root, with made-up contents.
RECORDED = {
    "things_eeg2/image_set/LICENSE.txt": b"THINGS license\n",
    "things_eeg2/image_set/image_metadata.npy": b"metadata",
    "things_eeg2/image_set/test_images/00001_wok/wok_12s.jpg": b"wok",
    "things_eeg2/image_set/training_images/00001_aardvark/aardvark_01b.jpg": b"a1",
    "things_eeg2/image_set/training_images/00001_aardvark/aardvark_02s.jpg": b"a2",
    "things_eeg2/image_set/training_images/00002_abacus/abacus_01b.jpg": b"ab1",
    "things_eeg2/preprocessed_data/sub-01/preprocessed_eeg_test.npy": b"eeg1t",
    "things_eeg2/preprocessed_data/sub-01/preprocessed_eeg_training.npy": b"eeg1",
}


def zipped(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def under(prefix: str) -> dict[str, bytes]:
    """Recorded files below a folder, keyed by their path inside it."""
    return {
        path.removeprefix(prefix): content
        for path, content in RECORDED.items()
        if path.startswith(prefix)
    }


# Archives in the shapes the code must handle: image zips with their own top
# folder, macOS metadata and an unrecorded file; an EEG zip whose files sit
# two folders deep, so only their names place them.
TRAINING_ZIP = zipped(
    {
        f"training_images/{name}": content
        for name, content in under("things_eeg2/image_set/training_images/").items()
    }
    | {"__MACOSX/training_images/._x.jpg": b"junk", "training_images/extra.txt": b"x"}
)
TEST_ZIP = zipped(
    {
        f"test_images/{name}": content
        for name, content in under("things_eeg2/image_set/test_images/").items()
    }
)
EEG_ZIP = zipped(
    {
        f"eeg_dataset/sub-01/{name}": content
        for name, content in under("things_eeg2/preprocessed_data/sub-01/").items()
    }
)
DOWNLOADS = {
    "training_images.zip": TRAINING_ZIP,
    "test_images.zip": TEST_ZIP,
    "image_metadata.npy": RECORDED["things_eeg2/image_set/image_metadata.npy"],
    "LICENSE.txt": RECORDED["things_eeg2/image_set/LICENSE.txt"],
    "sub-01.zip": EEG_ZIP,
    "sub-02.zip": b"another participant, never needed",
}


def listing(names: list[str], next_url: str | None = None) -> bytes:
    """One page of OSF's file listing for the given file names."""
    return json.dumps(
        {
            "data": [
                {
                    "attributes": {
                        "kind": "file",
                        "name": name,
                        "size": len(DOWNLOADS[name]),
                        "extra": {
                            "hashes": {
                                "sha256": hashlib.sha256(DOWNLOADS[name]).hexdigest()
                            }
                        },
                    },
                    "links": {"download": f"https://osf.io/download/{name}/"},
                }
                for name in names
            ]
            + [{"attributes": {"kind": "folder", "name": "old"}, "links": {}}],
            "links": {"next": next_url},
        }
    ).encode()


class FakeOsf:
    """Serves listings and downloads from memory and records every URL."""

    def __init__(self) -> None:
        """Listings of both OSF components and every downloadable file."""
        self.pages = {
            f"{OSF_API}/nodes/y63gw/files/osfstorage/": listing(
                [
                    "training_images.zip",
                    "test_images.zip",
                    "image_metadata.npy",
                    "LICENSE.txt",
                ]
            ),
            f"{OSF_API}/nodes/anp5v/files/osfstorage/": listing(
                ["sub-02.zip"], next_url="https://api.osf.io/page2"
            ),
            "https://api.osf.io/page2": listing(["sub-01.zip"]),
        }
        self.pages |= {
            f"https://osf.io/download/{name}/": content
            for name, content in DOWNLOADS.items()
        }
        self.requested: list[str] = []

    def __call__(self, url: str) -> AbstractContextManager[IO[bytes]]:
        """Open a URL as `urllib.request.urlopen` would."""
        self.requested.append(url)
        return io.BytesIO(self.pages[url])


@pytest.fixture
def manifest(tmp_path: Path) -> Manifest:
    """The manifest of the recorded files, as written on a local machine."""
    local = tmp_path / "local"
    for path, content in RECORDED.items():
        (local / path).parent.mkdir(parents=True, exist_ok=True)
        (local / path).write_bytes(content)
    return build_manifest(local)


def fetch(root: Path, manifest: Manifest, osf: FakeOsf, tmp_path: Path) -> list[str]:
    workdir = tmp_path / "downloads"
    workdir.mkdir(exist_ok=True)
    return fetch_things_eeg2(root, manifest, osf, workdir)


def test_every_recorded_file_has_its_osf_source() -> None:
    eeg = PurePosixPath(
        "things_eeg2/preprocessed_data/sub-08/preprocessed_eeg_test.npy"
    )
    image = PurePosixPath("things_eeg2/image_set/training_images/00001_aardvark/a.jpg")
    assert source_of(eeg) == Source("anp5v", "sub-08.zip", eeg.parent, flatten=True)
    assert source_of(image) == Source(
        "y63gw",
        "training_images.zip",
        PurePosixPath("things_eeg2/image_set/training_images"),
    )
    assert source_of(PurePosixPath("things_eeg2/image_set/LICENSE.txt")) == Source(
        "y63gw", "LICENSE.txt", PurePosixPath("things_eeg2/image_set/LICENSE.txt")
    )
    assert source_of(PurePosixPath("notes/readme.txt")) is None


def test_an_empty_volume_receives_exactly_the_recorded_files(
    tmp_path: Path, manifest: Manifest
) -> None:
    root = tmp_path / "volume"
    osf = FakeOsf()
    report = fetch(root, manifest, osf, tmp_path)
    assert verify_files(root, manifest) == []
    assert sorted(report) == [
        "LICENSE.txt: 1 files written",
        "image_metadata.npy: 1 files written",
        "sub-01.zip: 2 files written",
        "test_images.zip: 1 files written",
        "training_images.zip: 3 files written",
    ]
    assert "https://osf.io/download/sub-02.zip/" not in osf.requested
    # Downloads are removed once unpacked.
    assert list((tmp_path / "downloads").iterdir()) == []


def test_a_complete_volume_downloads_nothing(
    tmp_path: Path, manifest: Manifest
) -> None:
    root = tmp_path / "volume"
    fetch(root, manifest, FakeOsf(), tmp_path)
    again = FakeOsf()
    report = fetch(root, manifest, again, tmp_path)
    assert again.requested == []
    assert "training_images.zip: 3 files already in place" in report


def test_only_the_source_of_a_changed_file_is_downloaded_again(
    tmp_path: Path, manifest: Manifest
) -> None:
    root = tmp_path / "volume"
    fetch(root, manifest, FakeOsf(), tmp_path)
    (root / "things_eeg2/image_set/test_images/00001_wok/wok_12s.jpg").write_bytes(
        b"WOK"
    )
    again = FakeOsf()
    fetch(root, manifest, again, tmp_path)
    downloads = [url for url in again.requested if "/download/" in url]
    assert downloads == ["https://osf.io/download/test_images.zip/"]
    assert verify_files(root, manifest) == []


def test_a_download_that_differs_from_osf_is_rejected(
    tmp_path: Path, manifest: Manifest
) -> None:
    osf = FakeOsf()
    osf.pages["https://osf.io/download/sub-01.zip/"] = EEG_ZIP + b"tampered"
    root = tmp_path / "volume"
    with pytest.raises(DataError, match=r"sub-01\.zip: download differs from OSF"):
        fetch(root, manifest, osf, tmp_path)
    assert not (root / "things_eeg2/preprocessed_data/sub-01").exists()


def test_an_archive_missing_a_recorded_file_is_rejected(
    tmp_path: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    partial = zipped({"test_images/other/other.jpg": b"o"})
    monkeypatch.setitem(DOWNLOADS, "test_images.zip", partial)
    osf = FakeOsf()
    with pytest.raises(DataError, match=r"test_images\.zip: has no file for"):
        fetch(tmp_path / "volume", manifest, osf, tmp_path)


def test_a_file_that_differs_from_the_manifest_is_not_kept(
    tmp_path: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(DOWNLOADS, "LICENSE.txt", b"another license\n")
    root = tmp_path / "volume"
    with pytest.raises(DataError, match=r"LICENSE\.txt: differs from the manifest"):
        fetch(root, manifest, FakeOsf(), tmp_path)
    assert list((root / "things_eeg2/image_set").glob("*LICENSE*")) == []


def test_unknown_records_stop_before_any_download(
    tmp_path: Path, manifest: Manifest
) -> None:
    extra = manifest.files[0].model_copy(update={"path": "notes/readme.txt"})
    widened = Manifest(files=(*manifest.files, extra))
    osf = FakeOsf()
    with pytest.raises(DataError, match=r"notes/readme\.txt: no known OSF source"):
        fetch(tmp_path / "volume", widened, osf, tmp_path)
    assert osf.requested == []


def test_a_file_missing_on_osf_is_named(tmp_path: Path, manifest: Manifest) -> None:
    osf = FakeOsf()
    osf.pages["https://api.osf.io/page2"] = listing([])
    with pytest.raises(
        DataError, match=r"sub-01\.zip: not found in OSF component anp5v"
    ):
        fetch(tmp_path / "volume", manifest, osf, tmp_path)


def test_nearest_neighbors_count_own_concept_matches() -> None:
    # Two tight clusters, and one image alone in its concept.
    vectors = np.array(
        [[1, 0], [0.99, 0.14], [0, 1], [0.14, 0.99], [0.7, 0.7]], dtype=np.float32
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    image_ids = ["a/1.jpg", "a/2.jpg", "b/1.jpg", "b/2.jpg", "c/1.jpg"]
    # Small chunks check that rows keep their own index across chunks.
    assert same_concept_neighbors(vectors, image_ids, chunk=2) == 4


def test_the_cache_and_runs_stay_outside_the_data_root() -> None:
    data = PurePosixPath(cloud.ENVIRONMENT["EEGDEC_DATA_ROOT"])
    for name in ("EEGDEC_CACHE_ROOT", "EEGDEC_RUNS_ROOT"):
        other = PurePosixPath(cloud.ENVIRONMENT[name])
        assert other.parent == PurePosixPath(cloud.VOLUME_MOUNT)
        assert data not in (other, *other.parents)
    assert data.parent == PurePosixPath(cloud.VOLUME_MOUNT)
