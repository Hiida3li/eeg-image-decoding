"""Tests for reconstructing images from decoded EEG.

The diffusion model and the CLIP teacher are replaced by a pair of fakes that
undo each other: the generator writes a vector's direction into an image's
pixels and the encoder reads it back. A reconstruction then scores exactly as
the vector it was generated from, so the tests can follow every vector from
the EEG to the report.
"""

import json
import re
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError
from torch import Tensor, nn

from eegdec import cli, reconstruct
from eegdec import image_embeddings as embeddings
from eegdec.cli import main
from eegdec.config import ConfigError, load_config
from eegdec.contrastive import (
    ContrastiveConfig,
    hold_out_concepts,
    load_best_encoder,
    train_contrastive,
)
from eegdec.data.splits import hash_key
from eegdec.data.things_eeg2 import EEGSplit
from eegdec.reconstruct import (
    GRID,
    REPORT,
    SETTINGS,
    ReconstructConfig,
    align,
    between_images_cosine,
    cached_scale,
    concept_name,
    contact_sheet,
    decode,
    fit_alignment,
    fit_validation_alignment,
    generate_images,
    grid_rows,
    identification,
    image_path,
    image_seed,
    make_grid,
    measure_scale,
    own_image_cosine,
)

CPU = torch.device("cpu")
REPO_ROOT = Path(__file__).resolve().parents[1]
FloatArray = np.ndarray[Any, np.dtype[np.float32]]
PixelArray = np.ndarray[Any, np.dtype[np.uint8]]
DIM = 8
NORM = 11.0  # the length the fake generator's encoder gives images

SMALL = ReconstructConfig(
    seed=0,
    encoder="tiny",
    repo="someone/some-unclip",
    revision="0123456789abcdef0123456789abcdef01234567",
    half_precision=False,
    num_inference_steps=2,
    guidance_scale=10.0,
    noise_level=0,
    size=64,
    batch_size=4,
    align=True,
    scale_images=16,
    grid_images=4,
)


def unit(vectors: np.ndarray[Any, Any]) -> FloatArray:
    scaled: FloatArray = (
        vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    ).astype(np.float32)
    return scaled


def to_pixels(vectors: np.ndarray[Any, Any]) -> PixelArray:
    """Images (n x 8 x 8 x 3) whose every row of pixels holds a direction."""
    row = np.rint(128 + 100 * unit(vectors)).astype(np.uint8)
    pixels: PixelArray = np.repeat(
        np.repeat(row[:, None, :, None], 8, axis=1), 3, axis=3
    )
    return pixels


def from_pixels(ready: Tensor) -> Tensor:
    """The direction written into images ready for the encoder (n x 3 x 8 x 8)."""
    return ((ready[:, 0, 0, :] * 0.5 + 0.5) * 255 - 128) / 100


class FakeUnclip:
    """Draws a vector's direction; records what it was asked to draw."""

    versions = {"diffusers": "fake"}  # noqa: RUF012 - read only

    def __init__(self) -> None:
        """Start with nothing drawn."""
        self.received: list[Tensor] = []
        self.seeds: list[int] = []

    def generate(self, vectors: Tensor, seeds: Sequence[int]) -> list[Image.Image]:
        """One image per vector, holding its direction."""
        self.received.append(vectors.clone())
        self.seeds += list(seeds)
        return [Image.fromarray(pixels) for pixels in to_pixels(vectors.numpy())]

    def embed(self, pixels: Tensor) -> Tensor:
        """The direction in the pixels, at the generator's own length."""
        return NORM * torch.nn.functional.normalize(from_pixels(pixels), dim=1)


PREPROCESSING = embeddings.Preprocessing(
    resize_crop=lambda image: image, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
)


def embed_files(files: Sequence[Path]) -> FloatArray:
    pixels = embeddings.pack_images(
        [file.read_bytes() for file in files], PREPROCESSING.resize_crop, workers=1
    )
    return embeddings.embed_pixels(
        pixels, encode=from_pixels, preprocessing=PREPROCESSING, device=CPU
    )


def ids(n: int, prefix: str = "") -> list[str]:
    return [f"{prefix}{i:05d}_thing{i}/thing{i}_01.jpg" for i in range(n)]


def vectors_of(n: int, seed: int = 0) -> FloatArray:
    return unit(np.random.default_rng(seed).normal(size=(n, DIM)))


def quiet(_: str) -> None:
    return None


def test_the_shipped_config_names_a_pinned_generator_and_a_trained_encoder() -> None:
    config = load_config(
        REPO_ROOT / "configs" / "reconstruct" / "unclip.yaml", ReconstructConfig
    )
    assert config.repo == "sd2-community/stable-diffusion-2-1-unclip-small"
    assert re.fullmatch(r"[0-9a-f]{40}", config.revision)
    assert (config.align, config.noise_level, config.size) == (True, 0, 768)
    encoder = REPO_ROOT / "configs" / "contrastive" / f"{config.encoder}.yaml"
    assert load_config(encoder, ContrastiveConfig).seed == config.seed


@pytest.mark.parametrize(
    "change",
    [
        {"revision": "main"},
        {"revision": "0123456"},
        {"repo": "no-owner"},
        {"encoder": "../mlp"},
        {"size": 100},
        {"noise_level": 1000},
        {"guidance_scale": 0.5},
    ],
)
def test_the_config_rejects_settings_that_cannot_work(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ReconstructConfig.model_validate(SMALL.model_dump() | change)


def test_decoding_averages_the_repetitions_first() -> None:
    encoder = nn.Sequential(nn.Flatten(), nn.Linear(12, DIM))
    eeg = np.random.default_rng(0).normal(size=(5, 6, 3, 4)).astype(np.float32)
    decoded = decode(encoder, eeg, device=CPU)
    with torch.no_grad():
        expected = encoder(torch.from_numpy(eeg.mean(axis=1))).numpy()
    np.testing.assert_allclose(decoded, expected, rtol=1e-6)
    assert decoded.dtype == np.float32
    assert decoded.shape == (5, DIM)
    # One repetition alone gives other vectors.
    assert not np.allclose(decode(encoder, eeg[:, :1], device=CPU), expected)


def test_alignment_undoes_a_shift_and_rescaling_of_every_dimension() -> None:
    rng = np.random.default_rng(0)
    images = rng.normal(size=(50, DIM)).astype(np.float32)
    scale = rng.uniform(0.2, 3.0, size=DIM).astype(np.float32)
    offset = rng.normal(size=DIM).astype(np.float32)
    decoded = images * scale + offset
    alignment = fit_alignment(decoded, images)
    np.testing.assert_allclose(align(decoded, alignment), unit(images), atol=1e-5)
    # A vector that was not used for the statistics moves the same way.
    other = rng.normal(size=(3, DIM)).astype(np.float32)
    np.testing.assert_allclose(
        align(other * scale + offset, alignment), unit(other), atol=1e-5
    )


def test_alignment_uses_each_set_of_vectors_on_its_own() -> None:
    rng = np.random.default_rng(1)
    decoded = rng.normal(size=(40, DIM)).astype(np.float32)
    images = rng.normal(size=(40, DIM)).astype(np.float32)
    paired = fit_alignment(decoded, images)
    shuffled = fit_alignment(decoded, images[rng.permutation(40)])
    for name in ("decoded_mean", "decoded_scale", "image_mean", "image_scale"):
        np.testing.assert_allclose(
            getattr(shuffled, name), getattr(paired, name), rtol=1e-6
        )
    with pytest.raises(ValueError, match="decoded vectors for"):
        fit_alignment(decoded, images[:10])


def test_a_constant_dimension_does_not_divide_by_zero() -> None:
    rng = np.random.default_rng(2)
    decoded = rng.normal(size=(20, DIM)).astype(np.float32)
    images = rng.normal(size=(20, DIM)).astype(np.float32)
    decoded[:, 0] = 0.25
    images[:, 1] = -0.5
    aligned = align(decoded, fit_alignment(decoded, images))
    assert np.isfinite(aligned).all()
    np.testing.assert_allclose(np.linalg.norm(aligned, axis=1), 1, rtol=1e-6)


CONCEPTS = [f"{c:05d}_concept{c}" for c in range(1, 31) for _ in range(10)]
IMAGE_IDS = [f"{concept}/image_{i % 10:02d}.jpg" for i, concept in enumerate(CONCEPTS)]
MIXING = np.random.default_rng(42).normal(size=(DIM, 12))


def synthetic(
    image_ids: Sequence[str], n_repetitions: int, seed: int
) -> tuple[EEGSplit, FloatArray]:
    """EEG that encodes its image's vector, and the vectors."""
    rng = np.random.default_rng(seed)
    vectors = unit(rng.normal(size=(len(image_ids), DIM)))
    signal = vectors @ MIXING
    noise = rng.normal(size=(len(image_ids), n_repetitions, 12))
    eeg = signal[:, None, :] + 0.5 * noise
    split = EEGSplit(
        eeg=eeg.reshape(len(image_ids), n_repetitions, 3, 4).astype(np.float32),
        image_ids=tuple(image_ids),
        concepts=tuple(image_id.split("/")[0] for image_id in image_ids),
        channels=("O1", "Oz", "O2"),
        times_s=np.arange(4) / 100,
    )
    return split, vectors


def test_the_alignment_is_measured_on_the_validation_concepts_only() -> None:
    split, vectors = synthetic(IMAGE_IDS, 4, seed=0)
    encoder = nn.Sequential(nn.Flatten(), nn.Linear(12, DIM))
    holdout = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=3)
    rows = np.sort(holdout.draws.ravel())
    assert len(rows) == 50
    expected = fit_alignment(
        decode(encoder, split.eeg[rows], device=CPU), vectors[rows]
    )
    # Poison every image the run trained on: none of them may be read.
    eeg = split.eeg.copy()
    poisoned_vectors = vectors.copy()
    eeg[holdout.fit_rows] = np.nan
    poisoned_vectors[holdout.fit_rows] = np.nan
    poisoned = EEGSplit(
        eeg=eeg,
        image_ids=split.image_ids,
        concepts=split.concepts,
        channels=split.channels,
        times_s=split.times_s,
    )
    alignment = fit_validation_alignment(
        encoder, poisoned, poisoned_vectors, n_concepts=5, seed=3, device=CPU
    )
    for name in ("decoded_mean", "decoded_scale", "image_mean", "image_scale"):
        np.testing.assert_allclose(
            getattr(alignment, name), getattr(expected, name), rtol=1e-6
        )
    # Another seed holds out other concepts, so the statistics differ.
    other = fit_validation_alignment(
        encoder, split, vectors, n_concepts=5, seed=4, device=CPU
    )
    assert not np.allclose(other.image_mean, expected.image_mean)


def test_identification_counts_two_way_wins_and_top_k() -> None:
    candidates = vectors_of(6)
    perfect = identification(candidates, candidates)
    assert (perfect["two_way"], perfect["top1"], perfect["top5"]) == (1.0, 1.0, 1.0)
    assert perfect["ranks"] == [0] * 6
    # Query 0 is nearest to candidate 1, then 2, then its own: rank 2 of 5 others.
    queries = candidates.copy()
    queries[0] = unit((candidates[1] * 3 + candidates[2] * 2 + candidates[0])[None])[0]
    scores = identification(queries, candidates)
    assert scores["ranks"][0] == 2
    assert scores["two_way"] == pytest.approx(1 - (2 / 6) / 5)
    assert scores["top1"] == pytest.approx(5 / 6)
    assert scores["top5"] == 1.0


def test_identical_queries_score_nothing() -> None:
    # Ties count against the right candidate.
    candidates = vectors_of(5)
    scores = identification(np.zeros_like(candidates), candidates)
    assert (scores["two_way"], scores["top1"]) == (0.0, 0.0)


def test_cosines_describe_how_far_vectors_lie_from_images() -> None:
    images = vectors_of(10)
    assert own_image_cosine(images, images) == pytest.approx(1.0)
    assert own_image_cosine(-images, images) == pytest.approx(-1.0)
    expected = np.mean(
        [images[i] @ images[j] for i in range(10) for j in range(10) if i != j]
    )
    assert between_images_cosine(images) == pytest.approx(float(expected))


def test_an_image_has_its_own_seed() -> None:
    assert image_seed(0, "a/a.jpg") == hash_key(0, "a/a.jpg")
    assert image_seed(0, "a/a.jpg") != image_seed(1, "a/a.jpg")
    assert image_seed(0, "a/a.jpg") != image_seed(0, "b/b.jpg")
    torch.Generator().manual_seed(image_seed(0, "a/a.jpg"))  # torch accepts it


def generate_into(
    directory: Path, vectors: FloatArray, image_ids: Sequence[str], **changes: Any
) -> tuple[list[Path], FakeUnclip, list[str]]:
    unclip = FakeUnclip()
    lines: list[str] = []
    settings: dict[str, Any] = {
        "settings": {"norm": 1.0},
        "seed": 0,
        "batch_size": 4,
        "log": lines.append,
    }
    paths = generate_images(
        vectors, image_ids, unclip.generate, directory, **(settings | changes)
    )
    return paths, unclip, lines


def test_every_vector_becomes_one_image_with_its_own_seed(tmp_path: Path) -> None:
    vectors, image_ids = vectors_of(10), ids(10)
    commits: list[int] = []
    paths, unclip, lines = generate_into(
        tmp_path / "a", vectors, image_ids, after_batch=lambda: commits.append(1)
    )
    assert paths == [image_path(tmp_path / "a", row) for row in range(10)]
    assert paths[3].name == "003.png"
    assert [len(batch) for batch in unclip.received] == [4, 4, 2]
    assert len(commits) == 3
    assert unclip.seeds == [image_seed(0, image_id) for image_id in image_ids]
    np.testing.assert_allclose(embed_files(paths), vectors, atol=0.02)
    assert re.fullmatch(
        r"generated 10/10 images after \d+ s \(\d+\.\d s per image\)", lines[-1]
    )
    # Another batch size draws the same images from the same seeds.
    other, single, _ = generate_into(tmp_path / "b", vectors, image_ids, batch_size=1)
    assert single.seeds == unclip.seeds
    assert [p.read_bytes() for p in other] == [p.read_bytes() for p in paths]


def test_a_stopped_run_continues_where_it_was(tmp_path: Path) -> None:
    vectors, image_ids = vectors_of(10), ids(10)
    paths, _, _ = generate_into(tmp_path, vectors, image_ids)
    kept = {path: path.read_bytes() for path in paths}
    for row in (2, 7, 8):
        paths[row].unlink()
    again, unclip, lines = generate_into(tmp_path, vectors, image_ids)
    assert lines[0] == f"keeping 7 images already in {tmp_path}"
    assert unclip.seeds == [image_seed(0, image_ids[row]) for row in (2, 7, 8)]
    assert {path: path.read_bytes() for path in again} == kept
    # Nothing is left to draw the third time.
    _, idle, _ = generate_into(tmp_path, vectors, image_ids)
    assert idle.received == []


def test_a_folder_is_never_filled_from_two_sets_of_vectors(tmp_path: Path) -> None:
    vectors, image_ids = vectors_of(6), ids(6)
    generate_into(tmp_path, vectors, image_ids)
    recorded = json.loads((tmp_path / SETTINGS).read_text(encoding="utf-8"))
    assert recorded["norm"] == 1.0
    assert recorded["image_ids"] == image_ids
    with pytest.raises(ConfigError, match="other vectors or settings"):
        generate_into(tmp_path, vectors_of(6, seed=1), image_ids)
    with pytest.raises(ConfigError, match="other vectors or settings"):
        generate_into(tmp_path, vectors, image_ids, settings={"norm": 2.0})
    with pytest.raises(ConfigError, match="other vectors or settings"):
        generate_into(tmp_path, vectors, ids(6, prefix="x"))


def test_blank_or_missing_images_stop_the_run(tmp_path: Path) -> None:
    vectors, image_ids = vectors_of(4), ids(4)

    def blank(vectors: Tensor, seeds: Sequence[int]) -> list[Image.Image]:
        return [Image.new("RGB", (8, 8), "black") for _ in seeds]

    def short(vectors: Tensor, seeds: Sequence[int]) -> list[Image.Image]:
        return [Image.fromarray(pixels) for pixels in to_pixels(vectors.numpy())][1:]

    settings: dict[str, Any] = {
        "settings": {},
        "seed": 0,
        "batch_size": 4,
        "log": quiet,
    }
    with pytest.raises(RuntimeError, match="is blank; half precision"):
        generate_images(vectors, image_ids, blank, tmp_path / "a", **settings)
    assert not list((tmp_path / "a").glob("*.png"))
    with pytest.raises(RuntimeError, match="3 images for 4 vectors"):
        generate_images(vectors, image_ids, short, tmp_path / "b", **settings)
    with pytest.raises(ValueError, match="4 vectors for 3 images"):
        generate_images(vectors, image_ids[:3], blank, tmp_path / "c", **settings)


def test_the_scale_is_the_length_of_the_generators_own_embeddings() -> None:
    cached = vectors_of(20)
    lengths = torch.linspace(9, 13, 20)

    def embed(pixels: Tensor) -> Tensor:
        # The last column says which image a row is, whatever its batch.
        rows = [int(row) for row in pixels[:, -1]]
        return pixels[:, :-1] * lengths[rows, None]

    indexed = torch.cat([torch.from_numpy(cached), torch.arange(20.0)[:, None]], dim=1)
    scale = measure_scale(embed, indexed, cached, batch_size=8)
    assert scale["images"] == 20
    assert scale["norm"] == pytest.approx(11.0, rel=1e-5)
    assert scale["norm_sd"] == pytest.approx(float(lengths.double().std()), rel=1e-5)
    assert scale["agreement"] == pytest.approx(1.0, abs=1e-5)
    assert scale["agreement_min"] == pytest.approx(1.0, abs=1e-5)


def test_a_generator_of_another_embedding_space_is_refused() -> None:
    cached = vectors_of(20)
    elsewhere = torch.from_numpy(vectors_of(20, seed=9))
    with pytest.raises(ConfigError, match="not conditioned on the space"):
        measure_scale(lambda pixels: 11 * pixels, elsewhere, cached)


def test_the_scale_is_measured_once_and_belongs_to_its_generator(
    tmp_path: Path,
) -> None:
    calls: list[int] = []

    def measure() -> dict[str, float]:
        calls.append(1)
        return {"norm": 11.0}

    path = tmp_path / "run" / "scale.json"
    key = {"revision": "a", "scale_images": 4}
    first = cached_scale(path, key, measure)
    second = cached_scale(path, key, measure)
    assert first == second == {"key": key, "norm": 11.0}
    assert len(calls) == 1
    with pytest.raises(ConfigError, match="another generator or sample"):
        cached_scale(path, key | {"revision": "b"}, measure)


def test_reconstructions_are_generated_at_the_scale_and_scored(tmp_path: Path) -> None:
    image_vectors, image_ids = vectors_of(12), ids(12)
    # Vectors near their images, but two of them swapped.
    conditioning = unit(image_vectors + 0.1 * vectors_of(12, seed=5))
    conditioning[[0, 1]] = conditioning[[1, 0]]
    unclip = FakeUnclip()
    result = reconstruct.reconstruct(
        conditioning,
        image_vectors,
        image_ids,
        SMALL,
        directory=tmp_path,
        generate=unclip.generate,
        embed_files=embed_files,
        norm=NORM,
        log=quiet,
    )
    received = torch.cat(unclip.received)
    torch.testing.assert_close(received.norm(dim=1), torch.full((12,), NORM))
    np.testing.assert_allclose(unit(received.numpy()), conditioning, atol=1e-6)
    expected = identification(conditioning, image_vectors)
    assert result["reconstructed"]["ranks"] == expected["ranks"]
    assert result["reconstructed"]["top1"] == pytest.approx(10 / 12)
    assert result["generation_seconds"] >= 0
    recorded = json.loads((tmp_path / SETTINGS).read_text(encoding="utf-8"))
    assert recorded["config"] == SMALL.model_dump(mode="json")
    assert recorded["norm"] == NORM


def test_the_grid_shows_images_chosen_by_hash_not_by_score() -> None:
    image_ids = ids(40)
    rows = grid_rows(image_ids, 6, seed=0)
    assert rows == sorted(rows)
    assert len(set(rows)) == 6
    keys = sorted(hash_key(0, image_id) for image_id in image_ids)
    assert {hash_key(0, image_ids[row]) for row in rows} == set(keys[:6])
    assert grid_rows(image_ids, 6, seed=1) != rows
    assert grid_rows(image_ids[:3], 6, seed=0) == [0, 1, 2]


def solid(color: tuple[int, int, int]) -> PixelArray:
    return np.full((8, 8, 3), color, dtype=np.uint8)


def test_the_contact_sheet_puts_each_reconstruction_beside_its_image(
    tmp_path: Path,
) -> None:
    seen = np.stack([solid((250, 0, 0)), solid((0, 250, 0)), solid((0, 0, 250))])
    files: dict[str, list[Path]] = {"a": [], "b": []}
    for name, shade in (("a", 100), ("b", 200)):
        for index in range(3):
            path = tmp_path / f"{name}{index}.png"
            Image.fromarray(solid((shade, shade, 10 * index))).save(path)
            files[name].append(path)
    sheet = contact_sheet(
        seen, [("one", files["a"]), ("two", files["b"])], ["x", "y", "z"], cell=20
    )
    # Two groups of three tiles per row, two rows, a line of text above each
    # row of tiles and below the last.
    assert sheet.size == (120, 22 + 2 * (20 + 22))
    assert sheet.getpixel((10, 32)) == (250, 0, 0)
    assert sheet.getpixel((30, 32)) == (100, 100, 0)
    assert sheet.getpixel((50, 32)) == (200, 200, 0)
    assert sheet.getpixel((70, 32)) == (0, 250, 0)
    assert sheet.getpixel((110, 32)) == (200, 200, 10)
    assert sheet.getpixel((10, 74)) == (0, 0, 250)
    assert sheet.getpixel((50, 74)) == (200, 200, 20)
    with pytest.raises(ValueError, match="2 files of one for 3 images"):
        contact_sheet(seen, [("one", files["a"][:2])], ["x", "y", "z"])
    with pytest.raises(ValueError, match="1 captions for 3 images"):
        contact_sheet(seen, [("one", files["a"])], ["x"])


def test_concepts_read_naturally() -> None:
    assert concept_name("00001_aircraft_carrier/aircraft_carrier_06s.jpg") == (
        "aircraft carrier"
    )
    assert concept_name("wok/wok_12s.jpg") == "wok"


# --- The commands, with the models replaced by the fakes ----------------------

ENCODER = ContrastiveConfig(
    seed=0,
    validation_concepts=5,
    hidden=32,
    dropout=0.1,
    batch_size=16,
    epochs=4,
    learning_rate=0.003,
    weight_decay=0.001,
)
TEST_IDS = [f"{c:05d}_seen{c}/seen{c}_01.jpg" for c in range(1, 21)]


@pytest.fixture
def commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A trained tiny encoder, fake models, and what the commands asked for."""
    training, training_vectors = synthetic(IMAGE_IDS, 4, seed=0)
    test, test_vectors = synthetic(TEST_IDS, 6, seed=1)
    runs = tmp_path / "runs"
    train_contrastive(
        training,
        training_vectors,
        ENCODER,
        run_dir=runs / "contrastive" / "tiny" / "sub-01",
        device=CPU,
        log=quiet,
    )
    vectors = {"training": training_vectors, "test": test_vectors}
    splits = {"training": training, "test": test}
    # The cache lists test images in another order than the EEG does.
    cache_order = {"training": list(IMAGE_IDS), "test": TEST_IDS[::-1]}
    asked: dict[str, Any] = {"partitions": [], "pixels": [], "unclip": FakeUnclip()}

    def fake_loader(**kwargs: Any) -> EEGSplit:
        asked["partitions"].append((kwargs["subject"], kwargs["partition"]))
        return splits[kwargs["partition"]]

    def fake_embeddings(
        cache_root: Path, teacher: Any, partition: str, image_ids: Sequence[str]
    ) -> FloatArray:
        row = {image_id: i for i, image_id in enumerate(splits[partition].image_ids)}
        return vectors[partition][[row[image_id] for image_id in image_ids]]

    def fake_pixels(
        cache_root: Path, teacher: Any, partition: str
    ) -> tuple[list[str], PixelArray]:
        asked["pixels"].append(partition)
        order = cache_order[partition]
        return order, to_pixels(fake_embeddings(cache_root, teacher, partition, order))

    def fake_unclip(config: ReconstructConfig, cache_dir: Path, device: Any) -> Any:
        asked["generator"] = (config.repo, config.revision, cache_dir)
        return asked["unclip"]

    (tmp_path / "data").mkdir()
    configs = tmp_path / "configs"
    (configs / "reconstruct").mkdir(parents=True)
    (configs / "contrastive").mkdir()
    (configs / "contrastive" / "tiny.yaml").write_text(
        json.dumps(ENCODER.model_dump(mode="json", exclude_defaults=True))
    )
    config = configs / "reconstruct" / "small.yaml"
    config.write_text(json.dumps(SMALL.model_dump(mode="json")), encoding="utf-8")
    manifest = tmp_path / "datasets.lock.yaml"
    manifest.write_text("files: []\n", encoding="utf-8")
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("EEGDEC_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("EEGDEC_RUNS_ROOT", str(runs))
    monkeypatch.setattr(cli, "load_things_eeg2", fake_loader)
    monkeypatch.setattr(embeddings, "load_embeddings", fake_embeddings)
    monkeypatch.setattr(embeddings, "load_pixels", fake_pixels)
    monkeypatch.setattr(embeddings, "teacher_preprocessing", lambda _: PREPROCESSING)
    monkeypatch.setattr(embeddings, "fetch_weights", lambda teacher, cache: cache)
    monkeypatch.setattr(embeddings, "build_encoder", lambda *_: from_pixels)
    monkeypatch.setattr(reconstruct, "load_unclip", fake_unclip)
    asked["options"] = [
        "--config",
        str(config),
        "--device",
        "cpu",
        "--data-config",
        str(REPO_ROOT / "configs" / "data" / "things_eeg2.yaml"),
        "--manifest",
        str(manifest),
    ]
    asked["config"] = config
    asked["root"] = runs / "reconstruct" / "small"
    asked["vectors"] = vectors
    asked["cache"] = tmp_path / "cache"
    return asked


def test_the_decoded_command_follows_the_eeg_to_scored_images(
    commands: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    commits: list[int] = []
    status = main(
        ["reconstruct", "decoded", "--subject", "1", *commands["options"]],
        after_checkpoint=lambda: commits.append(1),
    )
    assert status == 0
    # The test EEG is decoded; the training EEG is read for the alignment only.
    assert commands["partitions"] == [(1, "test"), (1, "training")]
    # The generator's scale is measured on training images, never on the test's.
    assert commands["pixels"] == ["training"]
    assert commands["generator"] == (
        SMALL.repo,
        SMALL.revision,
        commands["cache"] / "huggingface",
    )
    directory = commands["root"] / "sub-01"
    report = json.loads((directory / REPORT).read_text(encoding="utf-8"))
    assert (report["source"], report["subject"]) == ("decoded", "sub-01")
    assert report["config"] == SMALL.model_dump(mode="json")
    assert report["image_ids"] == TEST_IDS
    assert report["encoder"]["config"] == "tiny"
    assert report["encoder"]["checkpoint"]["file"] == "best.pt"
    assert report["versions"] == {"diffusers": "fake"}
    assert report["scale"]["norm"] == pytest.approx(NORM, rel=1e-3)
    assert report["scale"]["images"] == 16
    assert report["scale"]["agreement"] > 0.999
    # The encoder decodes well above the chance of 20 images.
    assert report["decoded"]["top1"] >= 0.5
    assert report["decoded"]["two_way"] >= 0.9
    # What was drawn is the aligned vector at the generator's scale, and the
    # fake pair scores an image exactly as the vector it was drawn from.
    received = torch.cat(commands["unclip"].received)
    assert len(received) == 20
    torch.testing.assert_close(
        received.norm(dim=1),
        torch.full((20,), report["scale"]["norm"]),
        rtol=1e-5,
        atol=0,
    )
    assert report["reconstructed"]["ranks"] == report["aligned"]["ranks"]
    # And the aligned vector is the decoded one moved by the validation
    # concepts' statistics, worked out here from the run on its own.
    encoder, _ = load_best_encoder(
        commands["root"].parents[1] / "contrastive" / "tiny" / "sub-01",
        ENCODER,
        dim=DIM,
        device=CPU,
    )
    training, training_vectors = synthetic(IMAGE_IDS, 4, seed=0)
    test, _ = synthetic(TEST_IDS, 6, seed=1)
    decoded = decode(encoder, test.eeg, device=CPU)
    alignment = fit_validation_alignment(
        encoder, training, training_vectors, n_concepts=5, seed=0, device=CPU
    )
    np.testing.assert_allclose(
        unit(received.numpy()), align(decoded, alignment), atol=1e-5
    )
    assert not np.allclose(unit(received.numpy()), decoded, atol=1e-3)
    assert set(report["cosine"]) == {
        "between_images",
        "decoded_to_own_image",
        "aligned_to_own_image",
    }
    assert len(commits) == 5  # 20 images in batches of 4
    assert len(list(directory.glob("*.png"))) == 20
    out = capsys.readouterr().out.splitlines()
    assert re.fullmatch(
        r"sub-01: decoded vectors win \d+\.\d% of two-way comparisons "
        r"\(chance 50\.0%\), top-1 \d+\.\d%, top-5 \d+\.\d%",
        out[0],
    )
    assert re.fullmatch(
        r"sub-01: 20 reconstructions win \d+\.\d% of two-way comparisons "
        r"\(chance 50\.0%\), top-1 \d+\.\d%, top-5 \d+\.\d%",
        out[1],
    )
    assert out[2] == f"wrote {directory / REPORT}"


def test_without_alignment_the_decoded_vectors_are_drawn_as_they_are(
    commands: dict[str, Any],
) -> None:
    settings = SMALL.model_dump(mode="json") | {"align": False}
    commands["config"].write_text(json.dumps(settings), encoding="utf-8")
    assert main(["reconstruct", "decoded", "--subject", "1", *commands["options"]]) == 0
    assert commands["partitions"] == [(1, "test")]
    report = json.loads(
        (commands["root"] / "sub-01" / REPORT).read_text(encoding="utf-8")
    )
    assert "aligned" not in report
    assert report["reconstructed"]["ranks"] == report["decoded"]["ranks"]


def test_the_ceiling_is_drawn_from_the_true_embeddings(
    commands: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["reconstruct", "ceiling", *commands["options"]]) == 0
    assert commands["partitions"] == []  # no EEG is read
    # Test images give the ids to draw; the scale comes from training images.
    assert commands["pixels"] == ["test", "training"]
    report = json.loads(
        (commands["root"] / "ceiling" / REPORT).read_text(encoding="utf-8")
    )
    assert report["source"] == "ceiling"
    assert "subject" not in report
    assert report["image_ids"] == TEST_IDS[::-1]
    received = unit(torch.cat(commands["unclip"].received).numpy())
    np.testing.assert_allclose(received, commands["vectors"]["test"][::-1], atol=1e-6)
    scores = report["reconstructed"]
    assert (scores["two_way"], scores["top1"]) == (1.0, 1.0)
    assert capsys.readouterr().out.splitlines()[0] == (
        "ceiling: 20 reconstructions win 100.0% of two-way comparisons "
        "(chance 50.0%), top-1 100.0%, top-5 100.0%"
    )


def test_both_reconstructions_of_an_image_start_from_the_same_noise(
    commands: dict[str, Any],
) -> None:
    assert main(["reconstruct", "decoded", "--subject", "1", *commands["options"]]) == 0
    decoded_seeds = dict(zip(TEST_IDS, commands["unclip"].seeds, strict=True))
    commands["unclip"].seeds.clear()
    assert main(["reconstruct", "ceiling", *commands["options"]]) == 0
    ceiling_seeds = dict(zip(TEST_IDS[::-1], commands["unclip"].seeds, strict=True))
    assert ceiling_seeds == decoded_seeds
    # The scale was measured once and shared.
    scale = json.loads((commands["root"] / "scale.json").read_text(encoding="utf-8"))
    assert scale["key"]["revision"] == SMALL.revision


def test_the_grid_matches_images_by_id_across_both_folders(
    commands: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    grid = [
        "reconstruct",
        "grid",
        "--subject",
        "1",
        "--config",
        str(commands["config"]),
    ]
    assert main(grid) == 1
    assert "no reconstructions in" in capsys.readouterr().err
    assert main(["reconstruct", "decoded", "--subject", "1", *commands["options"]]) == 0
    assert main(["reconstruct", "ceiling", *commands["options"]]) == 0
    capsys.readouterr()
    assert main(grid) == 0
    path = commands["root"] / "sub-01" / GRID
    assert capsys.readouterr().out == (
        f"wrote {path}; it shows THINGS images, so it must not be published\n"
    )
    with Image.open(path) as sheet:
        assert sheet.size == (2 * 3 * 224, 22 + 2 * (224 + 22))
        rows = grid_rows(TEST_IDS, SMALL.grid_images, SMALL.seed)
        seen = to_pixels(commands["vectors"]["test"][rows])
        for index, row in enumerate(rows):
            left = (index % 2) * 3 * 224
            top = 22 + (index // 2) * (224 + 22) + 100
            # The seen image and the reconstruction from its own embedding
            # hold the same direction; the fake draws it into the pixels.
            for column in (0, 1):
                tile = sheet.crop(
                    (left + column * 224, top, left + (column + 1) * 224, top + 1)
                )
                read = np.asarray(tile.resize((8, 1), Image.Resampling.NEAREST))
                # Within one gray level: the direction is rounded twice.
                np.testing.assert_allclose(
                    read[0].astype(int), seen[index, 0].astype(int), atol=1
                )
            assert row < len(TEST_IDS)


def test_make_grid_needs_both_folders_finished(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no reconstructions in"):
        make_grid(
            tmp_path / "sub-01",
            tmp_path / "ceiling",
            ids(2),
            np.zeros((2, 8, 8, 3), dtype=np.uint8),
            n_images=2,
            seed=0,
        )


def pins(path: Path) -> dict[str, str]:
    found = re.findall(r"^([A-Za-z0-9_.\-]+)==(\S+)", path.read_text(), re.MULTILINE)
    return {name.lower(): version for name, version in found}


def test_the_reconstruction_lock_shares_every_pin_with_the_main_lock() -> None:
    main_lock = pins(REPO_ROOT / "requirements" / "dev.lock")
    lock = pins(REPO_ROOT / "requirements" / "reconstruct.lock")
    shared = main_lock.keys() & lock.keys()
    assert {"torch", "numpy", "open-clip-torch", "huggingface-hub"} <= shared
    assert {name: lock[name] for name in shared} == {
        name: main_lock[name] for name in shared
    }
    with (REPO_ROOT / "pyproject.toml").open("rb") as file:
        extra = tomllib.load(file)["project"]["optional-dependencies"]["reconstruct"]
    for requirement in extra:
        name, _, version = requirement.partition("==")
        assert lock[name] == version, requirement
