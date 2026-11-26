"""CLIP image embeddings of the THINGS-EEG2 images, computed once and cached.

The EEG encoder learns to land near the embedding of the image that was seen,
so the image side is a fixed table with one L2-normalized vector per image.
Computing the table once, instead of in every training run, keeps training
cheap and gives every run identical targets.

The teacher is OpenAI's CLIP ViT-L/14, the image encoder NICE used (Song et
al., 2024), so results stay comparable with it. Its weights are the copy that
OpenCLIP loads from Hugging Face, pinned by commit and SHA-256. They were
trained with the QuickGELU activation, which the model config must match.
Every image is checked against the dataset manifest before anything is
embedded, so exactly the recorded images go into the table.

Embedding runs in two parts. Packing checks every image, resizes and crops
it as the teacher's preprocessing does, and saves a partition's 8-bit pixels
as one array. Embedding then reads that one file, instead of thousands of
small ones, and finishes the preprocessing (scaling and normalization) on the
device. The split happens before any rounding, so the encoder sees exactly
the input the full transform gives.
"""

import hashlib
import io
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from PIL import Image

from eegdec.data import things_eeg2
from eegdec.data.manifest import FileRecord, Manifest, sha256_file
from eegdec.data.things_eeg2 import DataError, Partition

FloatArray = npt.NDArray[np.float32]
PixelArray = npt.NDArray[np.uint8]
Encoder = Callable[[torch.Tensor], torch.Tensor]
Preprocess = Callable[[Image.Image], torch.Tensor]
ResizeCrop = Callable[[Image.Image], Image.Image]

IMAGE_SET = PurePosixPath("things_eeg2", "image_set")


@dataclass(frozen=True)
class Teacher:
    """A frozen image encoder and the exact weights file it is built from."""

    name: str  # folder of its embeddings in the cache
    model: str  # OpenCLIP model config
    pretrained_tag: str  # OpenCLIP tag whose preprocessing the weights expect
    repo: str  # Hugging Face repository of the weights
    revision: str  # commit of that repository
    filename: str
    sha256: str
    dim: int


CLIP_VIT_L_14 = Teacher(
    name="clip-vit-l-14-openai",
    model="ViT-L-14-quickgelu",
    pretrained_tag="openai",
    repo="timm/vit_large_patch14_clip_224.openai",
    revision="689a4528f64ee8a01e0710a91fa2c70793428860",
    filename="open_clip_model.safetensors",
    sha256="9ce2e8a8ebfff3793d7d375ad6d3c35cb9aebf3de7ace0fc7308accab7cd207e",
    dim=768,
)


def image_folder(partition: Partition) -> PurePosixPath:
    """Folder of a partition's images, relative to the data root."""
    return IMAGE_SET / f"{partition}_images"


def read_images(
    data_root: Path,
    manifest: Manifest,
    partition: Partition,
    progress: Callable[[int], None] | None = None,
) -> tuple[list[str], list[bytes]]:
    """Image ids and file contents of a partition, checked against the manifest.

    Image ids are "<concept folder>/<file name>", the form of
    `EEGSplit.image_ids`, in sorted order. Every file is read and checked
    before the first is packed, so a changed image stops the run at once.
    `progress` is called with the number of files read so far.
    """
    folder = f"{image_folder(partition)}/"
    records = sorted(
        (record.path.removeprefix(folder), record)
        for record in manifest.files
        if record.path.startswith(folder) and record.path.endswith(".jpg")
    )
    expected = things_eeg2.PARTITION_SIZES[partition][0]
    if len(records) != expected:
        raise DataError(
            [
                f"error: the manifest records {len(records)} {partition} images "
                f"under {folder}, expected {expected}; see docs/data.md"
            ]
        )
    problems = []
    contents = []
    for done, (_, record) in enumerate(records, start=1):
        try:
            contents.append(_checked_bytes(data_root, record))
        except DataError as exc:
            problems += exc.problems
        if progress is not None:
            progress(done)
    if problems:
        raise DataError(problems)
    return [image_id for image_id, _ in records], contents


def _checked_bytes(root: Path, record: FileRecord) -> bytes:
    try:
        content = (root / record.path).read_bytes()
    except OSError as exc:
        raise DataError(
            [f"error: {record.path}: cannot read ({exc.strerror})"]
        ) from exc
    if (
        len(content) != record.size
        or hashlib.sha256(content).hexdigest() != record.sha256
    ):
        raise DataError(
            [
                f"error: {record.path}: changed since it was recorded; download it "
                "again, or record it with `eegdec data manifest` if intended"
            ]
        )
    return content


@dataclass(frozen=True)
class Preprocessing:
    """A teacher's evaluation transform, split where pixels are still 8-bit.

    `resize_crop` works on images and gives the pixels that are packed.
    Scaling to [0, 1] and normalizing with `mean` and `std` happen later, on
    the device, in `normalize_pixels`.
    """

    resize_crop: ResizeCrop
    mean: tuple[float, ...]
    std: tuple[float, ...]


def pack_images(
    images: Sequence[bytes],
    resize_crop: ResizeCrop,
    *,
    workers: int = 8,
    progress: Callable[[int], None] | None = None,
) -> PixelArray:
    """JPEG images decoded, resized and cropped into one uint8 array.

    The array is images x height x width x 3, in input order. Images are
    decoded on `workers` threads; `progress` is called with the number of
    images packed so far.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    if not images:
        raise ValueError("no images to pack")
    pixels: PixelArray | None = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = pool.map(partial(_pixels, resize_crop=resize_crop), images)
        for i, row in enumerate(rows):
            if pixels is None:
                pixels = np.empty((len(images), *row.shape), dtype=np.uint8)
            elif row.shape != pixels.shape[1:]:
                raise ValueError(
                    f"image {i} was cropped to {row.shape}, the first to "
                    f"{pixels.shape[1:]}"
                )
            pixels[i] = row
            if progress is not None:
                progress(i + 1)
    assert pixels is not None
    return pixels


def _pixels(content: bytes, resize_crop: ResizeCrop) -> PixelArray:
    with Image.open(io.BytesIO(content)) as image:
        resized = resize_crop(image.convert("RGB"))
    pixels: PixelArray = np.asarray(resized, dtype=np.uint8)
    return pixels


def normalize_pixels(
    pixels: torch.Tensor, preprocessing: Preprocessing
) -> torch.Tensor:
    """Packed uint8 pixels (images x H x W x 3) as the encoder's input.

    The same operations, in the same order and precision, as torchvision's
    ToTensor and Normalize at the end of the full transform, so the result
    is identical to it.
    """
    mean = torch.tensor(preprocessing.mean, dtype=torch.float32, device=pixels.device)
    std = torch.tensor(preprocessing.std, dtype=torch.float32, device=pixels.device)
    scaled = pixels.permute(0, 3, 1, 2).float().div(255)
    return scaled.sub(mean.view(-1, 1, 1)).div(std.view(-1, 1, 1))


def embed_pixels(
    pixels: PixelArray,
    *,
    encode: Encoder,
    preprocessing: Preprocessing,
    device: torch.device,
    batch_size: int = 64,
    progress: Callable[[int], None] | None = None,
) -> FloatArray:
    """L2-normalized float32 embeddings of packed pixels, in input order.

    `progress` is called with the number of images embedded so far.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    if len(pixels) == 0:
        raise ValueError("no images to embed")
    chunks = []
    for start in range(0, len(pixels), batch_size):
        batch = torch.from_numpy(pixels[start : start + batch_size]).to(device)
        with torch.inference_mode():
            features = encode(normalize_pixels(batch, preprocessing)).float()
            # Normalized here rather than trusted to the encoder, so every
            # teacher's table holds unit vectors and dot products are cosines.
            unit = torch.nn.functional.normalize(features, dim=-1)
        chunks.append(unit.cpu().numpy())
        if progress is not None:
            progress(min(start + batch_size, len(pixels)))
    embeddings: FloatArray = np.concatenate(chunks).astype(np.float32)
    return embeddings


def pick_device(name: str) -> torch.device:
    """The named device, or with "auto" the fastest available one."""
    if name == "auto":
        if torch.backends.mps.is_available():
            name = "mps"
        elif torch.cuda.is_available():
            name = "cuda"
        else:
            name = "cpu"
    return torch.device(name)


def teacher_preprocess(teacher: Teacher) -> Preprocess:
    """The evaluation transform the teacher's weights were trained with.

    For OpenAI's CLIP: bicubic resize of the shorter side to 224 pixels, a
    224-pixel center crop, and normalization with OpenAI's channel statistics.
    """
    # Imported here so commands that never embed start without OpenCLIP.
    import open_clip

    cfg = open_clip.get_pretrained_cfg(teacher.model, teacher.pretrained_tag)
    image_size = open_clip.get_model_config(teacher.model)["vision_cfg"]["image_size"]
    preprocess: Preprocess = open_clip.image_transform(
        image_size,
        is_train=False,
        mean=cfg["mean"],
        std=cfg["std"],
        resize_mode=cfg["resize_mode"],
        interpolation=cfg["interpolation"],
    )
    return preprocess


def teacher_preprocessing(teacher: Teacher) -> Preprocessing:
    """The teacher's evaluation transform, split for packing.

    Everything before the conversion to a tensor (resize, crop, RGB) is
    packed; the conversion and the normalization are `normalize_pixels`.
    """
    parts = list(teacher_preprocess(teacher).transforms)  # type: ignore[attr-defined]
    *resize_crop, to_tensor, normalize = parts
    if type(to_tensor).__name__ not in {"ToTensor", "MaybeToTensor"} or not hasattr(
        normalize, "std"
    ):
        raise RuntimeError(
            f"{teacher.model} preprocessing does not end with a conversion to a "
            f"tensor and a normalization: {parts}"
        )
    from torchvision import transforms

    return Preprocessing(
        resize_crop=transforms.Compose(resize_crop),
        mean=tuple(normalize.mean),
        std=tuple(normalize.std),
    )


def fetch_weights(teacher: Teacher, cache_dir: Path) -> Path:
    """Download the pinned weights once and check them.

    The weights are fetched by commit, so the file cannot change under the
    same name, and their SHA-256 is checked before anything loads them.
    """
    from huggingface_hub import hf_hub_download

    weights = Path(
        hf_hub_download(
            repo_id=teacher.repo,
            filename=teacher.filename,
            revision=teacher.revision,
            cache_dir=cache_dir,
        )
    )
    if sha256_file(weights) != teacher.sha256:
        raise DataError(
            [
                f"error: {weights}: SHA-256 differs from the pinned "
                f"{teacher.sha256} of {teacher.repo}@{teacher.revision}; "
                "delete the file to download it again"
            ]
        )
    return weights


def build_encoder(teacher: Teacher, weights: Path, device: torch.device) -> Encoder:
    """The teacher's image encoder on `device`.

    `weights` must be a file that `fetch_weights` has checked.
    """
    import open_clip

    model = open_clip.create_model(
        teacher.model, pretrained=str(weights), require_pretrained=True
    )
    model.eval().to(device)
    encode: Encoder = model.encode_image
    return encode


def pixels_dir(cache_root: Path, teacher: Teacher) -> Path:
    """Folder of the images packed for a teacher's preprocessing."""
    return cache_root / "image_pixels" / teacher.name


def save_pixels(
    directory: Path,
    partition: Partition,
    image_ids: Sequence[str],
    pixels: PixelArray,
) -> list[Path]:
    """Write `<partition>.npy` and its record `<partition>.json`.

    The record holds the image ids and the array file's SHA-256, so a
    changed or half-written file is caught when it is loaded.
    """
    if pixels.shape[0] != len(image_ids):
        raise ValueError(f"{pixels.shape[0]} images for {len(image_ids)} image ids")
    directory.mkdir(parents=True, exist_ok=True)
    arrays = directory / f"{partition}.npy"
    partial_file = directory / f"{partition}.partial"
    with partial_file.open("wb") as file:
        np.save(file, pixels)
    partial_file.replace(arrays)
    record = {
        "partition": partition,
        "n_images": len(image_ids),
        "shape": list(pixels.shape),
        "sha256": sha256_file(arrays),
        "image_ids": list(image_ids),
    }
    record_path = directory / f"{partition}.json"
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return [arrays, record_path]


def load_pixels(
    cache_root: Path, teacher: Teacher, partition: Partition
) -> tuple[list[str], PixelArray]:
    """Image ids and packed pixels of a partition, checked against their record."""
    directory = pixels_dir(cache_root, teacher)
    arrays = directory / f"{partition}.npy"
    record_path = directory / f"{partition}.json"
    if not (arrays.is_file() and record_path.is_file()):
        raise DataError(
            [
                f"error: no packed {partition} images under {directory}; "
                "pack them with `eegdec embed pack`"
            ]
        )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    # Read once: the same bytes are checked and then parsed.
    content = arrays.read_bytes()
    if hashlib.sha256(content).hexdigest() != record["sha256"]:
        raise DataError([f"error: {arrays}: changed since it was written"])
    pixels: PixelArray = np.load(io.BytesIO(content), allow_pickle=False)
    image_ids = [str(image_id) for image_id in record["image_ids"]]
    if pixels.dtype != np.uint8 or pixels.shape[0] != len(image_ids):
        raise DataError(
            [f"error: {arrays}: holds {pixels.shape} {pixels.dtype}, not its record"]
        )
    return image_ids, pixels


def embeddings_dir(cache_root: Path, teacher: Teacher) -> Path:
    """Folder of a teacher's cached embeddings."""
    return cache_root / "image_embeddings" / teacher.name


def save_embeddings(
    directory: Path,
    partition: Partition,
    image_ids: Sequence[str],
    embeddings: FloatArray,
    info: dict[str, Any],
) -> list[Path]:
    """Write `<partition>.npz` and its record `<partition>.json`.

    The record holds the array file's SHA-256, so a changed or half-written
    file is caught when it is loaded.
    """
    if embeddings.shape[0] != len(image_ids):
        raise ValueError(
            f"{embeddings.shape[0]} embeddings for {len(image_ids)} image ids"
        )
    directory.mkdir(parents=True, exist_ok=True)
    arrays = directory / f"{partition}.npz"
    partial = directory / f"{partition}.partial"
    with partial.open("wb") as file:
        np.savez(file, embeddings=embeddings, image_ids=np.asarray(image_ids))
    partial.replace(arrays)
    record = {
        "partition": partition,
        "n_images": len(image_ids),
        "dim": int(embeddings.shape[1]),
        "sha256": sha256_file(arrays),
        **info,
    }
    record_path = directory / f"{partition}.json"
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return [arrays, record_path]


def load_embeddings(
    cache_root: Path,
    teacher: Teacher,
    partition: Partition,
    image_ids: Sequence[str],
) -> FloatArray:
    """The cached embeddings of `image_ids`, in that order (images x dim)."""
    directory = embeddings_dir(cache_root, teacher)
    arrays = directory / f"{partition}.npz"
    record_path = directory / f"{partition}.json"
    if not (arrays.is_file() and record_path.is_file()):
        raise DataError(
            [
                f"error: no {partition} embeddings under {directory}; "
                "compute them with `eegdec embed images`"
            ]
        )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if sha256_file(arrays) != record["sha256"]:
        raise DataError([f"error: {arrays}: changed since it was written"])
    if record["teacher"]["sha256"] != teacher.sha256:
        raise DataError(
            [f"error: {arrays}: computed with other weights than {teacher.name}"]
        )
    with np.load(arrays, allow_pickle=False) as content:
        embeddings = np.asarray(content["embeddings"], dtype=np.float32)
        stored_ids = [str(image_id) for image_id in content["image_ids"]]
    row = {image_id: i for i, image_id in enumerate(stored_ids)}
    missing = [image_id for image_id in image_ids if image_id not in row]
    if missing:
        raise DataError(
            [
                f"error: {arrays}: {len(missing)} images have no embedding, "
                f"such as {missing[0]}"
            ]
        )
    ordered: FloatArray = embeddings[[row[image_id] for image_id in image_ids]]
    return ordered


def teacher_info(teacher: Teacher, device: torch.device) -> dict[str, Any]:
    """What the embeddings were computed with, for their record."""
    import open_clip

    return {
        "teacher": asdict(teacher),
        "device": device.type,
        "open_clip": open_clip.__version__,
        "torch": torch.__version__,
    }
