"""Tests for packing the images, their CLIP embeddings and `eegdec embed`.

A tiny untrained encoder stands in for CLIP, so the tests run offline and fast.
The preprocessing is CLIP's own, so packing is tested as it really runs.
"""

import io
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import huggingface_hub
import numpy as np
import open_clip
import pytest
import torch
from PIL import Image
from torchvision import transforms

from eegdec import cli
from eegdec import image_embeddings as embeddings
from eegdec.cli import _progress, main
from eegdec.data import things_eeg2
from eegdec.data.manifest import Manifest, build_manifest, write_manifest
from eegdec.data.things_eeg2 import DataError
from eegdec.image_embeddings import (
    CLIP_VIT_L_14,
    Preprocessing,
    embed_pixels,
    load_embeddings,
    load_pixels,
    normalize_pixels,
    pack_images,
    read_images,
    save_embeddings,
    save_pixels,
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


TINY = Preprocessing(
    resize_crop=lambda image: image.resize((16, 16)),
    mean=(0.5, 0.4, 0.3),
    std=(0.2, 0.25, 0.3),
)


def jpeg(seed: int, size: tuple[int, int] = (32, 32)) -> bytes:
    """A random JPEG image of `size` (width, height)."""
    width, height = size
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG")
    return buffer.getvalue()


def random_pixels(n: int, seed: int = 0) -> np.ndarray[Any, np.dtype[np.uint8]]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, 16, 16, 3), dtype=np.uint8)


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
    reported: list[int] = []
    image_ids, contents = read_images(data_root, manifest, "training", reported.append)
    assert reported == [1, 2, 3, 4, 5, 6]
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


def test_packing_gives_exactly_clips_input() -> None:
    """Packed pixels, normalized later, equal CLIP's full transform bit for bit."""
    sizes = [(500, 500), (300, 200), (200, 331)]
    contents = [jpeg(seed, size) for seed, size in enumerate(sizes)]
    preprocessing = embeddings.teacher_preprocessing(CLIP_VIT_L_14)
    pixels = pack_images(contents, preprocessing.resize_crop, workers=2)
    assert pixels.shape == (3, 224, 224, 3)
    assert pixels.dtype == np.uint8
    full = embeddings.teacher_preprocess(CLIP_VIT_L_14)
    expected = torch.stack(
        [full(Image.open(io.BytesIO(content)).convert("RGB")) for content in contents]
    )
    assert torch.equal(
        normalize_pixels(torch.from_numpy(pixels), preprocessing), expected
    )


def test_packing_keeps_input_order_with_any_number_of_workers() -> None:
    contents = [jpeg(seed) for seed in range(7)]
    reported: list[int] = []
    one = pack_images(contents, TINY.resize_crop, workers=1)
    several = pack_images(
        contents, TINY.resize_crop, workers=3, progress=reported.append
    )
    np.testing.assert_array_equal(several, one)
    assert reported == [1, 2, 3, 4, 5, 6, 7]
    for row, content in zip(one, contents, strict=True):
        image = Image.open(io.BytesIO(content)).convert("RGB")
        np.testing.assert_array_equal(row, np.asarray(TINY.resize_crop(image)))


@pytest.mark.parametrize(
    ("images", "workers", "message"),
    [([b""], 0, "workers must be at least 1"), ([], 4, "no images to pack")],
)
def test_pack_rejects_bad_arguments(
    images: list[bytes], workers: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        pack_images(images, TINY.resize_crop, workers=workers)


def test_packed_images_must_share_one_size() -> None:
    contents = [jpeg(0, (32, 32)), jpeg(1, (40, 20))]
    with pytest.raises(ValueError, match=r"image 1 was cropped to \(20, 40, 3\)"):
        pack_images(contents, lambda image: image, workers=1)


def test_embeddings_are_unit_vectors_independent_of_batching() -> None:
    pixels = random_pixels(6)
    encoder = TinyEncoder()
    reported: list[int] = []
    batched = embed_pixels(
        pixels,
        encode=encoder,
        preprocessing=TINY,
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
        embed_pixels(pixels[i : i + 1], encode=encoder, preprocessing=TINY, device=CPU)
        for i in range(6)
    ]
    np.testing.assert_allclose(batched, np.concatenate(one_by_one), atol=1e-6)


def test_the_encoder_sees_normalized_pixels() -> None:
    pixels = random_pixels(2)
    seen: list[torch.Tensor] = []

    def encode(batch: torch.Tensor) -> torch.Tensor:
        seen.append(batch)
        return batch.flatten(1)

    embed_pixels(pixels, encode=encode, preprocessing=TINY, device=CPU)
    mean = torch.tensor(TINY.mean).view(-1, 1, 1)
    std = torch.tensor(TINY.std).view(-1, 1, 1)
    scaled = torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255
    torch.testing.assert_close(seen[0], (scaled - mean) / std)


@pytest.mark.parametrize(
    ("n_images", "batch_size", "message"),
    [(1, 0, "batch_size must be at least 1"), (0, 4, "no images to embed")],
)
def test_embed_rejects_bad_arguments(
    n_images: int, batch_size: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        embed_pixels(
            random_pixels(n_images),
            encode=TinyEncoder(),
            preprocessing=TINY,
            device=CPU,
            batch_size=batch_size,
        )


def test_packed_images_load_back_and_changes_are_caught(tmp_path: Path) -> None:
    pixels = random_pixels(6)
    directory = embeddings.pixels_dir(tmp_path, CLIP_VIT_L_14)
    save_pixels(directory, "training", TRAINING_IDS, pixels)
    assert sorted(p.name for p in directory.iterdir()) == [
        "training.json",
        "training.npy",
    ]
    image_ids, loaded = load_pixels(tmp_path, CLIP_VIT_L_14, "training")
    assert image_ids == TRAINING_IDS
    np.testing.assert_array_equal(loaded, pixels)
    with pytest.raises(DataError, match="pack them with `eegdec embed pack`"):
        load_pixels(tmp_path, CLIP_VIT_L_14, "test")
    with (directory / "training.npy").open("ab") as file:
        file.write(b"\0")
    with pytest.raises(DataError, match="changed since it was written"):
        load_pixels(tmp_path, CLIP_VIT_L_14, "training")


def test_saving_pixels_needs_one_id_per_image(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="6 images for 5 image ids"):
        save_pixels(tmp_path, "training", TRAINING_IDS[:5], random_pixels(6))


def saved(cache_root: Path) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Save embeddings of the training ids; return them in saved order."""
    vectors = embed_pixels(
        random_pixels(6), encode=TinyEncoder(), preprocessing=TINY, device=CPU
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
    """Environment for the commands, with the tiny encoder as the teacher."""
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
    ) -> embeddings.Encoder:
        assert path == weights, "the encoder was built from unchecked weights"
        return TinyEncoder()

    monkeypatch.setattr(embeddings, "fetch_weights", fetch)
    monkeypatch.setattr(embeddings, "build_encoder", build)
    return lock, loads


def timed(err: str) -> list[str]:
    """Stderr lines without their time, which must be whole seconds."""
    lines = []
    for line in err.splitlines():
        match = re.fullmatch(r"(.*) \d+ s", line)
        assert match, line
        lines.append(match.group(1))
    return lines


def test_the_commands_pack_then_embed_both_partitions(
    command_env: tuple[Path, list[Path]],
    data_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock, loads = command_env
    cadence: dict[str, int] = {}
    real_progress = cli._progress

    def progress(what: str, total: int, every: int = 256) -> Callable[[int], None]:
        cadence[what] = every
        return real_progress(what, total, every)

    monkeypatch.setattr(cli, "_progress", progress)
    assert main(["embed", "pack", "--manifest", str(lock), "--workers", "2"]) == 0
    assert loads == [], "packing fetched the weights"
    out, err = capsys.readouterr()
    pixel_dir = embeddings.pixels_dir(tmp_path / "cache", CLIP_VIT_L_14)
    lines = out.splitlines()
    assert re.fullmatch(r"training: 6 images, 224 x 224 pixels, \d+ s", lines[0])
    assert re.fullmatch(r"test: 2 images, 224 x 224 pixels, \d+ s", lines[1])
    assert lines[2:] == [f"wrote 4 files to {pixel_dir}"]
    assert timed(err) == [
        "training images read: 6/6 after",
        "checked 6 training images in",
        "test images read: 2/2 after",
        "checked 2 test images in",
        "training images packed: 6/6 after",
        "test images packed: 2/2 after",
    ]

    assert main(["embed", "images", "--device", "cpu", "--batch-size", "4"]) == 0
    assert loads == [tmp_path / "cache" / "huggingface"]
    out, err = capsys.readouterr()
    directory = embeddings.embeddings_dir(tmp_path / "cache", CLIP_VIT_L_14)
    lines = out.splitlines()
    assert lines[0].startswith("training: 6 images, 8 dimensions, ")
    assert lines[1].startswith("test: 2 images, 8 dimensions, ")
    assert lines[2:] == [f"wrote 4 files to {directory}"]
    assert timed(err) == [
        "loaded 6 packed training images in",
        "loaded 2 packed test images in",
        "weights ready in",
        "model on cpu in",
        "training images embedded: 6/6 after",
        "test images embedded: 2/2 after",
    ]
    # Reading and packing 16,740 images report every 1,024, embedding every 256.
    assert cadence == {
        "training images read": 1024,
        "test images read": 1024,
        "training images packed": 1024,
        "test images packed": 1024,
        "training images embedded": 256,
        "test images embedded": 256,
    }
    # Each stored row is the embedding of that image under CLIP's preprocessing.
    folder = data_root / embeddings.image_folder("test")
    full = embeddings.teacher_preprocess(CLIP_VIT_L_14)
    with torch.inference_mode():
        features = TinyEncoder()(
            torch.stack(
                [
                    full(Image.open(folder / image_id).convert("RGB"))
                    for image_id in TEST_IDS
                ]
            )
        )
    expected = torch.nn.functional.normalize(features, dim=-1).numpy()
    loaded = load_embeddings(tmp_path / "cache", CLIP_VIT_L_14, "test", TEST_IDS)
    np.testing.assert_allclose(loaded, expected, atol=1e-6)
    record = json.loads((directory / "test.json").read_text())
    assert record["teacher"]["revision"] == CLIP_VIT_L_14.revision
    assert record["device"] == "cpu"


def test_packing_checks_every_image_before_writing_any(
    command_env: tuple[Path, list[Path]],
    data_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lock, _ = command_env
    folder = data_root / embeddings.image_folder("test")
    (folder / TEST_IDS[0]).write_bytes(jpeg(999))
    assert main(["embed", "pack", "--manifest", str(lock)]) == 1
    assert TEST_IDS[0] in capsys.readouterr().err
    assert not embeddings.pixels_dir(tmp_path / "cache", CLIP_VIT_L_14).exists()


def test_embedding_needs_packed_images_before_loading_the_teacher(
    command_env: tuple[Path, list[Path]], capsys: pytest.CaptureFixture[str]
) -> None:
    _, loads = command_env
    assert main(["embed", "images", "--device", "cpu"]) == 1
    assert loads == []
    assert "pack them with `eegdec embed pack`" in capsys.readouterr().err


@pytest.mark.parametrize("every", [256, 1024])
def test_progress_is_reported_every_so_many_items_and_at_the_end(
    every: int, capsys: pytest.CaptureFixture[str]
) -> None:
    total = 2 * every + 100
    report = _progress("training images embedded", total, every=every)
    for done in range(64, total, 64):
        report(done)
    report(total)
    lines = capsys.readouterr().err.splitlines()
    counts = [line.split(" after ")[0] for line in lines]
    assert counts == [
        f"training images embedded: {every}/{total}",
        f"training images embedded: {2 * every}/{total}",
        f"training images embedded: {total}/{total}",
    ]


def test_by_default_progress_comes_every_256_items(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = _progress("test images embedded", 300)
    for done in range(1, 301):
        report(done)
    lines = capsys.readouterr().err.splitlines()
    assert [line.split(" after ")[0] for line in lines] == [
        "test images embedded: 256/300",
        "test images embedded: 300/300",
    ]
