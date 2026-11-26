"""Tests for the cached CLIP image embeddings and `eegdec embed images`.

A tiny untrained encoder stands in for CLIP, so the tests run offline and fast.
"""

import io
import json
import re
from pathlib import Path
from typing import Any

import huggingface_hub
import numpy as np
import open_clip
import pytest
import torch
from PIL import Image
from torchvision import transforms

from eegdec import image_embeddings as embeddings
from eegdec.cli import _progress, main
from eegdec.data import things_eeg2
from eegdec.data.manifest import Manifest, build_manifest, write_manifest
from eegdec.data.things_eeg2 import DataError
from eegdec.image_embeddings import (
    CLIP_VIT_L_14,
    embed_images,
    load_embeddings,
    read_images,
    save_embeddings,
)

CPU = torch.device("cpu")
TRAINING_IDS = [
    f"{concept}/{name}_{i:02d}b.jpg"
    for concept, name in [("00001_aardvark", "aardvark"), ("00002_abacus", "abacus")]
    for i in (1, 2, 3)
]
TEST_IDS = ["00001_aircraft_carrier/aircraft_carrier_06s.jpg", "00002_wok/wok_12s.jpg"]


class TinyEncoder(torch.nn.Module):
    """Average colors in a 4 x 4 grid, then a fixed random projection to 8-d."""

    def __init__(self) -> None:
        """Seeded, so every instance computes the same function."""
        super().__init__()
        torch.manual_seed(0)
        self.project = torch.nn.Linear(3 * 4 * 4, 8)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """One 8-d vector per image of a batch."""
        pooled = torch.nn.functional.adaptive_avg_pool2d(pixels, 4).flatten(1)
        projected: torch.Tensor = self.project(pooled)
        return projected


def tiny_preprocess(image: Image.Image) -> torch.Tensor:
    pixels = np.asarray(image.resize((16, 16)), dtype=np.float32) / 255
    return torch.from_numpy(pixels).permute(2, 0, 1)


def jpeg(seed: int) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """6 training and 2 test images, in the layout of the released image set."""
    root = tmp_path / "data"
    folders: dict[things_eeg2.Partition, list[str]] = {
        "training": TRAINING_IDS,
        "test": TEST_IDS,
    }
    for seed, (partition, image_ids) in enumerate(folders.items()):
        for i, image_id in enumerate(image_ids):
            path = Path(root, embeddings.image_folder(partition), image_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(jpeg(100 * seed + i))
    (root / embeddings.IMAGE_SET / "LICENSE.txt").write_text("THINGS\n")
    monkeypatch.setattr(
        things_eeg2, "PARTITION_SIZES", {"training": (6, 4), "test": (2, 80)}
    )
    return root


@pytest.fixture
def manifest(data_root: Path) -> Manifest:
    return build_manifest(data_root)


def test_images_are_read_in_sorted_order_with_eeg_ids(
    data_root: Path, manifest: Manifest
) -> None:
    image_ids, contents = read_images(data_root, manifest, "training")
    assert image_ids == sorted(TRAINING_IDS)
    folder = data_root / embeddings.image_folder("training")
    assert contents == [(folder / image_id).read_bytes() for image_id in image_ids]
    assert read_images(data_root, manifest, "test")[0] == TEST_IDS


def test_changed_and_missing_images_are_all_reported(
    data_root: Path, manifest: Manifest
) -> None:
    folder = data_root / embeddings.image_folder("training")
    # Same size, one byte different: only the checksum can tell.
    changed = bytearray((folder / TRAINING_IDS[1]).read_bytes())
    changed[len(changed) // 2] ^= 0xFF
    (folder / TRAINING_IDS[1]).write_bytes(bytes(changed))
    (folder / TRAINING_IDS[4]).unlink()
    with pytest.raises(DataError) as caught:
        read_images(data_root, manifest, "training")
    prefix = "things_eeg2/image_set/training_images"
    assert caught.value.problems == [
        f"error: {prefix}/{TRAINING_IDS[1]}: changed since it was recorded; download "
        "it again, or record it with `eegdec data manifest` if intended",
        f"error: {prefix}/{TRAINING_IDS[4]}: cannot read (No such file or directory)",
    ]


def test_the_image_count_must_match_the_partition(
    data_root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(things_eeg2.PARTITION_SIZES, "training", (7, 4))
    with pytest.raises(DataError, match=r"records 6 training images .* expected 7"):
        read_images(data_root, manifest, "training")


def test_embeddings_are_unit_vectors_independent_of_batching() -> None:
    images = [jpeg(seed) for seed in range(6)]
    encoder = TinyEncoder()
    reported: list[int] = []
    batched = embed_images(
        images,
        encode=encoder,
        preprocess=tiny_preprocess,
        device=CPU,
        batch_size=4,
        progress=reported.append,
    )
    assert batched.shape == (6, 8)
    assert batched.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(batched, axis=1), 1, rtol=1e-6)
    assert reported == [4, 6]
    # Each row is that image's embedding, whatever else shares its batch.
    one_by_one = [
        embed_images([image], encode=encoder, preprocess=tiny_preprocess, device=CPU)
        for image in images
    ]
    np.testing.assert_allclose(batched, np.concatenate(one_by_one), atol=1e-6)


@pytest.mark.parametrize(
    ("images", "batch_size", "message"),
    [([b""], 0, "batch_size must be at least 1"), ([], 4, "no images to embed")],
)
def test_embed_rejects_bad_arguments(
    images: list[bytes], batch_size: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        embed_images(
            images,
            encode=TinyEncoder(),
            preprocess=tiny_preprocess,
            device=CPU,
            batch_size=batch_size,
        )


def saved(cache_root: Path) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Save embeddings of the training ids; return them in saved order."""
    vectors = embed_images(
        [jpeg(seed) for seed in range(6)],
        encode=TinyEncoder(),
        preprocess=tiny_preprocess,
        device=CPU,
    )
    info = {"teacher": {"sha256": CLIP_VIT_L_14.sha256}}
    directory = embeddings.embeddings_dir(cache_root, CLIP_VIT_L_14)
    save_embeddings(directory, "training", TRAINING_IDS, vectors, info)
    return vectors


def test_saved_embeddings_load_in_any_requested_order(tmp_path: Path) -> None:
    vectors = saved(tmp_path)
    wanted = TRAINING_IDS[::-1]
    loaded = load_embeddings(tmp_path, CLIP_VIT_L_14, "training", wanted)
    np.testing.assert_array_equal(loaded, vectors[::-1])
    directory = embeddings.embeddings_dir(tmp_path, CLIP_VIT_L_14)
    assert sorted(p.name for p in directory.iterdir()) == [
        "training.json",
        "training.npz",
    ]
    record = json.loads((directory / "training.json").read_text())
    assert (record["n_images"], record["dim"]) == (6, 8)


def test_loading_rejects_unknown_ids_and_changed_files(tmp_path: Path) -> None:
    saved(tmp_path)
    with pytest.raises(DataError, match=r"1 images have no embedding, such as x\.jpg"):
        load_embeddings(tmp_path, CLIP_VIT_L_14, "training", ["x.jpg"])
    directory = embeddings.embeddings_dir(tmp_path, CLIP_VIT_L_14)
    record_path = directory / "training.json"
    record = json.loads(record_path.read_text())
    record["teacher"]["sha256"] = "0" * 64
    record_path.write_text(json.dumps(record))
    with pytest.raises(DataError, match="computed with other weights"):
        load_embeddings(tmp_path, CLIP_VIT_L_14, "training", TRAINING_IDS)
    with (directory / "training.npz").open("ab") as file:
        file.write(b"\0")
    with pytest.raises(DataError, match="changed since it was written"):
        load_embeddings(tmp_path, CLIP_VIT_L_14, "training", TRAINING_IDS)


def test_missing_embeddings_name_the_command(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="compute them with `eegdec embed images`"):
        load_embeddings(tmp_path, CLIP_VIT_L_14, "test", TEST_IDS)


def test_the_teacher_is_openclips_openai_vit_l_14() -> None:
    tag = open_clip.get_pretrained_cfg(
        CLIP_VIT_L_14.model, CLIP_VIT_L_14.pretrained_tag
    )
    config = open_clip.get_model_config(CLIP_VIT_L_14.model)
    assert tag["hf_hub"] == f"{CLIP_VIT_L_14.repo}/"
    # OpenAI trained with QuickGELU; a GELU model would load the same weights
    # without an error and quietly give worse embeddings.
    assert tag["quick_gelu"] is True
    assert config["quick_gelu"] is True
    assert config["embed_dim"] == CLIP_VIT_L_14.dim


def test_the_preprocessing_is_clips_evaluation_transform() -> None:
    pipeline = embeddings.teacher_preprocess(CLIP_VIT_L_14).transforms  # type: ignore[attr-defined]
    resize, crop = pipeline[0], pipeline[1]
    normalize = pipeline[-1]
    assert isinstance(resize, transforms.Resize)
    assert resize.size == 224
    assert resize.interpolation == transforms.InterpolationMode.BICUBIC
    assert isinstance(crop, transforms.CenterCrop)
    assert crop.size == (224, 224)
    assert isinstance(normalize, transforms.Normalize)
    assert tuple(normalize.mean) == open_clip.OPENAI_DATASET_MEAN
    assert tuple(normalize.std) == open_clip.OPENAI_DATASET_STD


def test_weights_are_checked_before_they_are_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "weights.safetensors"
    fake.write_bytes(b"not the weights")
    requests: list[dict[str, Any]] = []

    def download(**kwargs: Any) -> str:
        requests.append(kwargs)
        return str(fake)

    def never(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("weights with a wrong checksum were loaded")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(open_clip, "create_model", never)
    with pytest.raises(DataError, match="SHA-256 differs from the pinned"):
        embeddings.fetch_weights(CLIP_VIT_L_14, tmp_path / "hub")
    assert requests == [
        {
            "repo_id": CLIP_VIT_L_14.repo,
            "filename": CLIP_VIT_L_14.filename,
            "revision": CLIP_VIT_L_14.revision,
            "cache_dir": tmp_path / "hub",
        }
    ]


def test_devices_resolve_to_torch_devices() -> None:
    assert embeddings.pick_device("cpu") == CPU
    assert embeddings.pick_device("auto").type in {"mps", "cuda", "cpu"}


@pytest.fixture
def command_env(
    data_root: Path,
    manifest: Manifest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, list[Path]]:
    """Environment for the command, with the tiny encoder as the teacher."""
    lock = tmp_path / "datasets.lock.yaml"
    write_manifest(manifest, lock)
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(data_root))
    monkeypatch.setenv("EEGDEC_CACHE_ROOT", str(tmp_path / "cache"))
    loads: list[Path] = []
    weights = tmp_path / "checked.safetensors"

    def fetch(teacher: embeddings.Teacher, cache_dir: Path) -> Path:
        loads.append(cache_dir)
        return weights

    def build(
        teacher: embeddings.Teacher, path: Path, device: torch.device
    ) -> tuple[embeddings.Encoder, embeddings.Preprocess]:
        assert path == weights, "the encoder was built from unchecked weights"
        return TinyEncoder(), tiny_preprocess

    monkeypatch.setattr(embeddings, "fetch_weights", fetch)
    monkeypatch.setattr(embeddings, "build_encoder", build)
    return lock, loads


def test_the_command_embeds_both_partitions(
    command_env: tuple[Path, list[Path]],
    data_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lock, loads = command_env
    args = ["embed", "images", "--manifest", str(lock), "--device", "cpu"]
    assert main([*args, "--batch-size", "4"]) == 0
    assert loads == [tmp_path / "cache" / "huggingface"]
    out, err = capsys.readouterr()
    directory = embeddings.embeddings_dir(tmp_path / "cache", CLIP_VIT_L_14)
    lines = out.splitlines()
    assert lines[0].startswith("training: 6 images, 8 dimensions, ")
    assert lines[1].startswith("test: 2 images, 8 dimensions, ")
    assert lines[2] == f"wrote 4 files to {directory}"
    timed = [
        "checked 6 training images in ",
        "checked 2 test images in ",
        "weights ready in ",
        "model on cpu in ",
        "training: 6/6 after ",
        "test: 2/2 after ",
    ]
    err_lines = err.splitlines()
    assert len(err_lines) == len(timed)
    for line, start in zip(err_lines, timed, strict=True):
        assert re.fullmatch(re.escape(start) + r"\d+ s", line), line
    folder = data_root / embeddings.image_folder("test")
    expected = embed_images(
        [(folder / image_id).read_bytes() for image_id in TEST_IDS],
        encode=TinyEncoder(),
        preprocess=tiny_preprocess,
        device=CPU,
    )
    loaded = load_embeddings(tmp_path / "cache", CLIP_VIT_L_14, "test", TEST_IDS)
    np.testing.assert_allclose(loaded, expected, atol=1e-6)
    record = json.loads((directory / "test.json").read_text())
    assert record["teacher"]["revision"] == CLIP_VIT_L_14.revision
    assert record["device"] == "cpu"


def test_the_command_checks_images_before_loading_the_teacher(
    command_env: tuple[Path, list[Path]],
    data_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lock, loads = command_env
    folder = data_root / embeddings.image_folder("test")
    (folder / TEST_IDS[0]).write_bytes(jpeg(999))
    assert main(["embed", "images", "--manifest", str(lock), "--device", "cpu"]) == 1
    assert loads == []
    assert TEST_IDS[0] in capsys.readouterr().err


def test_progress_is_reported_every_256_images_and_at_the_end(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = _progress("training", 600)
    for done in range(64, 600, 64):
        report(done)
    report(600)
    lines = capsys.readouterr().err.splitlines()
    counts = [line.split(" after ")[0] for line in lines]
    assert counts == ["training: 256/600", "training: 512/600", "training: 600/600"]
