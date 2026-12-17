"""Images reconstructed from decoded EEG with a pretrained diffusion model.

A contrastive encoder turns EEG into a unit vector in CLIP's image space.
Stable unCLIP (Rombach et al., 2022, after Ramesh et al., 2022) was trained to
turn CLIP ViT-L/14 image embeddings back into images, so it can draw what a
decoded vector describes. Nothing is trained here.

Between the EEG and the image:

1. Decode: the test EEG, averaged over its repetitions, goes through a
   finished run's best encoder.
2. Align: decoded vectors lie apart from image embeddings, because the
   contrastive loss only asks for the right image to score highest. Each
   dimension is therefore shifted and rescaled from the statistics of decoded
   vectors to those of image embeddings (as Ozcelik and VanRullen, 2023, do
   for fMRI). The statistics come from the concepts held out for validation,
   which the encoder never trained on, so the test partition shapes nothing.
3. Generate: the vector gets the length the generator's own image encoder
   gives real images, and conditions the diffusion model in place of an
   image.

The same images are also generated from the true embeddings of the test
images: the ceiling, what a perfect decoder would give. Every reconstruction
is embedded with the CLIP teacher and scored by whether it identifies the
image that was seen.

Reconstructions, and the grid that shows them beside the images seen, stay in
the run folder, outside the repository: the THINGS images' terms forbid
distributing them or modified versions.
"""

import hashlib
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field
from torch import Tensor, nn

from eegdec.config import ConfigError, FrozenConfig
from eegdec.contrastive import hold_out_concepts, retrieval_ranks
from eegdec.data.splits import hash_key
from eegdec.data.things_eeg2 import EEGSplit

FloatArray = npt.NDArray[np.float32]
PixelArray = npt.NDArray[np.uint8]

REPORT = "reconstruction.json"  # scores and settings, in the run folder
SETTINGS = "settings.json"  # what a folder's images were generated from
SCALE = "scale.json"  # the generator's embedding length, measured once
GRID = "grid.png"
# The generator's image encoder and the cached embeddings must describe a
# training image alike; a lower mean cosine means another embedding space.
MIN_AGREEMENT = 0.98
# An image whose pixels barely vary was not drawn: half precision can overflow
# into a blank image.
MIN_PIXEL_SPREAD = 2.0


class ReconstructConfig(FrozenConfig):
    """The decoder, the generator and how images are generated."""

    seed: int
    # The contrastive config (configs/contrastive/<name>.yaml) whose finished
    # runs give the decoded vectors.
    encoder: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    # Stable unCLIP on Hugging Face, and the commit that pins its weights.
    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    half_precision: bool
    num_inference_steps: int = Field(ge=1)
    guidance_scale: float = Field(ge=1)
    # Noise added to the conditioning vector, 0 to 999; 0 adds almost none.
    noise_level: int = Field(ge=0, le=999)
    size: int = Field(ge=64, multiple_of=8)  # height and width, in pixels
    batch_size: int = Field(ge=1)
    # Move decoded vectors to where image embeddings lie before generating.
    align: bool
    # Training images that measure the length of the generator's embeddings.
    scale_images: int = Field(ge=2)
    # Test images shown in the grid, chosen by hash, not by how well they came out.
    grid_images: int = Field(ge=1)


class Generate(Protocol):
    """Draws one image per conditioning vector, each from its own seed."""

    def __call__(self, vectors: Tensor, seeds: Sequence[int]) -> list[Image.Image]:
        """Images for `vectors` (images x dim), in order."""
        ...


def decode(encoder: nn.Module, eeg: FloatArray, *, device: torch.device) -> FloatArray:
    """Unit vectors (images x dim) for EEG averaged over all its repetitions.

    `eeg` is images x repetitions x channels x times.
    """
    encoder.eval()
    with torch.no_grad():
        vectors = encoder(torch.from_numpy(eeg.mean(axis=1)).to(device))
    decoded: FloatArray = vectors.cpu().numpy().astype(np.float32)
    return decoded


@dataclass(frozen=True)
class Alignment:
    """Per-dimension mean and spread of decoded vectors and of image embeddings."""

    decoded_mean: FloatArray
    decoded_scale: FloatArray
    image_mean: FloatArray
    image_scale: FloatArray


def fit_alignment(decoded: FloatArray, image_vectors: FloatArray) -> Alignment:
    """The statistics that move decoded vectors to where image embeddings lie.

    Row i of `decoded` belongs to row i of `image_vectors`; only each set's
    own mean and standard deviation per dimension are used, never the pairing.
    A constant dimension gets scale 1 instead of a division by zero.
    """
    if decoded.shape != image_vectors.shape:
        raise ValueError(
            f"{decoded.shape} decoded vectors for {image_vectors.shape} image vectors"
        )

    def spread(vectors: FloatArray) -> FloatArray:
        std = vectors.std(axis=0, dtype=np.float64)
        scale: FloatArray = np.where(std > 0, std, 1.0).astype(np.float32)
        return scale

    return Alignment(
        decoded_mean=decoded.mean(axis=0, dtype=np.float64).astype(np.float32),
        decoded_scale=spread(decoded),
        image_mean=image_vectors.mean(axis=0, dtype=np.float64).astype(np.float32),
        image_scale=spread(image_vectors),
    )


def align(vectors: FloatArray, alignment: Alignment) -> FloatArray:
    """Decoded vectors with the image embeddings' statistics, at unit length."""
    standardized = (vectors - alignment.decoded_mean) / alignment.decoded_scale
    moved = standardized * alignment.image_scale + alignment.image_mean
    aligned: FloatArray = (moved / np.linalg.norm(moved, axis=1, keepdims=True)).astype(
        np.float32
    )
    return aligned


def fit_validation_alignment(
    encoder: nn.Module,
    split: EEGSplit,
    image_vectors: FloatArray,
    *,
    n_concepts: int,
    seed: int,
    device: torch.device,
) -> Alignment:
    """The alignment measured on the concepts a run held out for validation.

    `split` is the participant's training partition and `image_vectors` its
    unit CLIP vectors; `n_concepts` and `seed` are the run's own, so these are
    exactly the images its encoder never trained on. Their EEG is decoded
    from the average of their repetitions, as the test's is.
    """
    holdout = hold_out_concepts(
        split.image_ids, split.concepts, n_concepts=n_concepts, seed=seed
    )
    rows = np.sort(holdout.draws.ravel())
    return fit_alignment(
        decode(encoder, split.eeg[rows], device=device), image_vectors[rows]
    )


def identification(queries: FloatArray, candidates: FloatArray) -> dict[str, Any]:
    """How well each query identifies its own candidate among all of them.

    Query i belongs to candidate i. `two_way` is the share of comparisons
    with one other candidate that the right one wins (chance 0.5); `top1` and
    `top5` are the retrieval accuracies among all candidates. Ties count
    against the right candidate. `ranks` holds each query's rank, 0 the best.
    """
    ranks = retrieval_ranks(torch.from_numpy(queries), torch.from_numpy(candidates))
    others = len(ranks) - 1
    return {
        "two_way": float(1 - ranks.double().mean() / others),
        "top1": float((ranks < 1).double().mean()),
        "top5": float((ranks < 5).double().mean()),
        "ranks": [int(rank) for rank in ranks],
    }


def own_image_cosine(vectors: FloatArray, image_vectors: FloatArray) -> float:
    """Mean cosine between each unit vector and its own image's unit vector."""
    return float(np.mean(np.sum(vectors * image_vectors, axis=1, dtype=np.float64)))


def between_images_cosine(image_vectors: FloatArray) -> float:
    """Mean cosine between the unit vectors of two different images."""
    similarity = image_vectors.astype(np.float64) @ image_vectors.T
    n = len(similarity)
    return float((similarity.sum() - np.trace(similarity)) / (n * (n - 1)))


def image_seed(seed: int, image_id: str) -> int:
    """The seed of an image's noise: its own, whatever else is in the batch.

    The reconstruction from EEG and the one from the true embedding of the
    same image thus start from the same noise and differ by the vector only.
    """
    return hash_key(seed, image_id)


def image_path(directory: Path, row: int) -> Path:
    """Where the reconstruction of the image in row `row` is written."""
    return directory / f"{row:03d}.png"


def generate_images(
    vectors: FloatArray,
    image_ids: Sequence[str],
    generate: Generate,
    directory: Path,
    *,
    settings: dict[str, Any],
    seed: int,
    batch_size: int,
    log: Callable[[str], None],
    after_batch: Callable[[], None] | None = None,
) -> list[Path]:
    """Write one PNG per vector into `directory` and return the files in order.

    Images already there are kept, so a stopped run continues where it was;
    `after_batch` runs after every batch written, for example to commit a
    Modal Volume. `settings` describes what the images are made from and is
    kept beside them: a folder made from other vectors or settings is an
    error, not a mix of both.
    """
    if len(vectors) != len(image_ids):
        raise ValueError(f"{len(vectors)} vectors for {len(image_ids)} images")
    fingerprint = settings | {
        "vectors_sha256": hashlib.sha256(
            np.ascontiguousarray(vectors, dtype=np.float32).tobytes()
        ).hexdigest(),
        "image_ids": list(image_ids),
    }
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / SETTINGS
    if record.is_file():
        if json.loads(record.read_text(encoding="utf-8")) != fingerprint:
            raise ConfigError(
                [
                    f"error: {directory} holds reconstructions made from other "
                    "vectors or settings; delete it or give the config a new name"
                ]
            )
    else:
        record.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    paths = [image_path(directory, row) for row in range(len(vectors))]
    missing = [row for row, path in enumerate(paths) if not path.is_file()]
    if len(missing) < len(paths):
        log(f"keeping {len(paths) - len(missing)} images already in {directory}")
    started = time.perf_counter()
    for start in range(0, len(missing), batch_size):
        rows = missing[start : start + batch_size]
        images = generate(
            torch.from_numpy(vectors[rows]),
            [image_seed(seed, image_ids[row]) for row in rows],
        )
        if len(images) != len(rows):
            raise RuntimeError(f"{len(images)} images for {len(rows)} vectors")
        for row, image in zip(rows, images, strict=True):
            if np.asarray(image, dtype=np.float64).std() < MIN_PIXEL_SPREAD:
                raise RuntimeError(
                    f"the image of {image_ids[row]} is blank; half precision may "
                    "have overflowed, try half_precision: false"
                )
            partial = paths[row].with_suffix(".partial")
            image.save(partial, format="PNG")
            partial.replace(paths[row])
        if after_batch is not None:
            after_batch()
        done = start + len(rows)
        seconds = time.perf_counter() - started
        log(
            f"generated {done}/{len(missing)} images after {seconds:.0f} s "
            f"({seconds / done:.1f} s per image)"
        )
    return paths


def measure_scale(
    embed: Callable[[Tensor], Tensor],
    pixels: Tensor,
    cached: FloatArray,
    *,
    batch_size: int = 64,
) -> dict[str, float]:
    """The length of the generator's own image embeddings, checked against the cache.

    `pixels` are images ready for the encoder and `cached` the unit vectors of
    the same images from the embedding cache. The generator must embed them in
    the same direction: if it does not, it is conditioned on another space
    than the one the EEG encoder was trained into, and nothing it drew from a
    decoded vector would mean anything.
    """
    norms, cosines = [], []
    for start in range(0, len(pixels), batch_size):
        with torch.inference_mode():
            raw = embed(pixels[start : start + batch_size]).float().cpu()
        length = raw.norm(dim=1)
        expected = torch.from_numpy(cached[start : start + batch_size])
        norms.append(length)
        cosines.append((raw / length[:, None] * expected).sum(dim=1))
    norm = torch.cat(norms).double()
    agreement = torch.cat(cosines).double()
    if float(agreement.mean()) < MIN_AGREEMENT:
        raise ConfigError(
            [
                "error: the generator's image encoder and the cached embeddings "
                f"have a mean cosine of {float(agreement.mean()):.3f}, below "
                f"{MIN_AGREEMENT}; the generator is not conditioned on the space "
                "the EEG encoder was trained into"
            ]
        )
    return {
        "images": len(norm),
        "norm": float(norm.mean()),
        "norm_sd": float(norm.std()),
        "agreement": float(agreement.mean()),
        "agreement_min": float(agreement.min()),
    }


def cached_scale(
    path: Path, key: dict[str, Any], measure: Callable[[], dict[str, float]]
) -> dict[str, Any]:
    """The scale recorded at `path` for `key`, measured and recorded if absent.

    The ceiling and every participant's reconstructions then share one
    measurement. A record made for another generator or sample is an error.
    """
    if path.is_file():
        record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if record["key"] != key:
            raise ConfigError(
                [
                    f"error: {path} was measured for another generator or sample; "
                    "delete it or give the config a new name"
                ]
            )
        return record
    record = {"key": key, **measure()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def reconstruct(
    conditioning: FloatArray,
    image_vectors: FloatArray,
    image_ids: Sequence[str],
    config: ReconstructConfig,
    *,
    directory: Path,
    generate: Generate,
    embed_files: Callable[[Sequence[Path]], FloatArray],
    norm: float,
    log: Callable[[str], None],
    after_batch: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Generate an image from every unit vector and score what was generated.

    `conditioning` and `image_vectors` are unit vectors of the same images:
    what the generator is given, and the true embeddings the results are
    scored against. `embed_files` gives the unit CLIP vectors of image files.
    Returns the scores of the reconstructions and how long generating took.
    """
    started = time.perf_counter()
    paths = generate_images(
        conditioning * np.float32(norm),
        image_ids,
        generate,
        directory,
        settings={"config": config.model_dump(mode="json"), "norm": norm},
        seed=config.seed,
        batch_size=config.batch_size,
        log=log,
        after_batch=after_batch,
    )
    seconds = time.perf_counter() - started
    scores = identification(embed_files(paths), image_vectors)
    return {"reconstructed": scores, "generation_seconds": seconds}


def write_report(directory: Path, report: dict[str, Any]) -> Path:
    """Write `reconstruction.json` into a run folder."""
    path = directory / REPORT
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def read_report(directory: Path) -> dict[str, Any]:
    """A finished run's `reconstruction.json`."""
    path = directory / REPORT
    if not path.is_file():
        raise ConfigError(
            [f"error: no reconstructions in {directory}; generate them first"]
        )
    report: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return report


def grid_rows(image_ids: Sequence[str], n: int, seed: int) -> list[int]:
    """Rows of the `n` images shown in the grid: those with the smallest keys.

    The choice depends on the seed and the image ids only, so it cannot favor
    images that came out well.
    """
    ranked = sorted(
        range(len(image_ids)), key=lambda row: (hash_key(seed, image_ids[row]), row)
    )
    return sorted(ranked[: min(n, len(image_ids))])


def contact_sheet(
    seen: PixelArray,
    columns: Sequence[tuple[str, Sequence[Path]]],
    captions: Sequence[str],
    *,
    cell: int = 224,
    per_row: int = 2,
) -> Image.Image:
    """Seen images beside their reconstructions, a caption under each group.

    `seen` holds one image per group (groups x height x width x 3); each of
    `columns` is a heading and one file per group. Groups fill rows of
    `per_row`.
    """
    for heading, files in columns:
        if len(files) != len(seen):
            raise ValueError(f"{len(files)} files of {heading} for {len(seen)} images")
    if len(captions) != len(seen):
        raise ValueError(f"{len(captions)} captions for {len(seen)} images")
    font = ImageFont.load_default(size=14)
    text_height = 22
    group_width = cell * (1 + len(columns))
    n_rows = -(-len(seen) // per_row)
    sheet = Image.new(
        "RGB",
        (group_width * per_row, text_height + n_rows * (cell + text_height)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    headings = ["seen", *(heading for heading, _ in columns)]
    for group in range(per_row):
        for column, heading in enumerate(headings):
            draw.text(
                (group * group_width + column * cell + 4, 3),
                heading,
                fill="black",
                font=font,
            )
    for index in range(len(seen)):
        left = (index % per_row) * group_width
        top = text_height + (index // per_row) * (cell + text_height)
        tiles = [Image.fromarray(seen[index])]
        for _, files in columns:
            with Image.open(files[index]) as image:
                tiles.append(image.convert("RGB"))
        for column, tile in enumerate(tiles):
            sheet.paste(tile.resize((cell, cell)), (left + column * cell, top))
        draw.text((left + 4, top + cell + 3), captions[index], fill="black", font=font)
    return sheet


def concept_name(image_id: str) -> str:
    """A readable concept from an image id: "00012_bike/b.jpg" gives "bike"."""
    folder = image_id.split("/")[0]
    return folder.partition("_")[2].replace("_", " ") or folder


def make_grid(
    decoded_dir: Path,
    ceiling_dir: Path,
    seen_ids: Sequence[str],
    seen: PixelArray,
    *,
    n_images: int,
    seed: int,
) -> Path:
    """Write `grid.png` into `decoded_dir`: seen, from its embedding, from EEG.

    Both folders must hold finished reconstructions. `seen` are the test
    images as packed for the teacher, in the order of `seen_ids`. Images are
    matched by id, so the folders may list them in different orders.
    """
    decoded = read_report(decoded_dir)
    ceiling = read_report(ceiling_dir)
    ids: list[str] = decoded["image_ids"]
    rows = grid_rows(ids, n_images, seed)
    seen_row = {image_id: row for row, image_id in enumerate(seen_ids)}
    ceiling_row = {image_id: row for row, image_id in enumerate(ceiling["image_ids"])}
    vector_ranks = decoded["decoded"]["ranks"]
    image_ranks = decoded["reconstructed"]["ranks"]
    captions = [
        f"{concept_name(ids[row])}: decoded rank {vector_ranks[row] + 1}, "
        f"reconstruction rank {image_ranks[row] + 1} of {len(ids)}"
        for row in rows
    ]
    sheet = contact_sheet(
        seen[[seen_row[ids[row]] for row in rows]],
        [
            (
                "from its embedding",
                [image_path(ceiling_dir, ceiling_row[ids[row]]) for row in rows],
            ),
            ("from EEG", [image_path(decoded_dir, row) for row in rows]),
        ],
        captions,
    )
    path = decoded_dir / GRID
    sheet.save(path, format="PNG")
    return path


class Unclip:
    """Stable unCLIP on a device: images from vectors, and its own embeddings."""

    def __init__(
        self, pipeline: Any, config: ReconstructConfig, versions: dict[str, str]
    ) -> None:
        """Wrap a loaded `StableUnCLIPImg2ImgPipeline`."""
        self.pipeline = pipeline
        self.config = config
        self.versions = versions

    def generate(self, vectors: Tensor, seeds: Sequence[int]) -> list[Image.Image]:
        """One image per vector (images x dim), each from its own seed.

        The vectors take the place of the embedding the pipeline would
        compute from an input image. A generator per image makes its noise
        independent of the batch it is drawn in.
        """
        unet = self.pipeline.unet
        output = self.pipeline(
            prompt=[""] * len(vectors),
            image_embeds=vectors.to(device=unet.device, dtype=unet.dtype),
            noise_level=self.config.noise_level,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            height=self.config.size,
            width=self.config.size,
            generator=[torch.Generator().manual_seed(seed) for seed in seeds],
        )
        images: list[Image.Image] = list(output.images)
        return images

    def embed(self, pixels: Tensor) -> Tensor:
        """The image encoder's embeddings of images ready for it, not normalized."""
        encoder = self.pipeline.image_encoder
        embeddings: Tensor = encoder(
            pixels.to(device=encoder.device, dtype=encoder.dtype)
        ).image_embeds
        return embeddings


def load_unclip(
    config: ReconstructConfig, cache_dir: Path, device: torch.device
) -> Unclip:
    """Stable unCLIP at the config's pinned commit, on `device`.

    The weights are fetched by commit into `cache_dir`, so they cannot change
    under the same name.
    """
    # Imported here: diffusers is installed in the reconstruction container only.
    import diffusers
    from diffusers import StableUnCLIPImg2ImgPipeline

    pipeline = StableUnCLIPImg2ImgPipeline.from_pretrained(
        config.repo,
        revision=config.revision,
        cache_dir=cache_dir,
        dtype=torch.float16 if config.half_precision else torch.float32,
        use_safetensors=True,
    )
    pipeline.set_progress_bar_config(disable=True)
    versions = {"diffusers": diffusers.__version__, "torch": torch.__version__}
    return Unclip(pipeline.to(device), config, versions)
