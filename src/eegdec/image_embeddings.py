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
"""

import hashlib
import io
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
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
Encoder = Callable[[torch.Tensor], torch.Tensor]
Preprocess = Callable[[Image.Image], torch.Tensor]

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
    data_root: Path, manifest: Manifest, partition: Partition
) -> tuple[list[str], list[bytes]]:
    """Image ids and file contents of a partition, checked against the manifest.

    Image ids are "<concept folder>/<file name>", the form of
    `EEGSplit.image_ids`, in sorted order. Every file is read and checked
    before the first is embedded, so a changed image stops the run at once.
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
    for _, record in records:
        try:
            contents.append(_checked_bytes(data_root, record))
        except DataError as exc:
            problems += exc.problems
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


def embed_images(
    images: Sequence[bytes],
    *,
    encode: Encoder,
    preprocess: Preprocess,
    device: torch.device,
    batch_size: int = 64,
    progress: Callable[[int], None] | None = None,
) -> FloatArray:
    """L2-normalized float32 embeddings of JPEG images, in input order.

    `progress` is called with the number of images embedded so far.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    if not images:
        raise ValueError("no images to embed")
    chunks = []
    for start in range(0, len(images), batch_size):
        pixels = torch.stack(
            [
                _decoded(content, preprocess)
                for content in images[start : start + batch_size]
            ]
        )
        with torch.inference_mode():
            features = encode(pixels.to(device)).float()
            # Normalized here rather than trusted to the encoder, so every
            # teacher's table holds unit vectors and dot products are cosines.
            unit = torch.nn.functional.normalize(features, dim=-1)
        chunks.append(unit.cpu().numpy())
        if progress is not None:
            progress(min(start + batch_size, len(images)))
    embeddings: FloatArray = np.concatenate(chunks).astype(np.float32)
    return embeddings


def _decoded(content: bytes, preprocess: Preprocess) -> torch.Tensor:
    with Image.open(io.BytesIO(content)) as image:
        return preprocess(image.convert("RGB"))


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


def build_encoder(
    teacher: Teacher, weights: Path, device: torch.device
) -> tuple[Encoder, Preprocess]:
    """The teacher's image encoder on `device`, and its preprocessing.

    `weights` must be a file that `fetch_weights` has checked.
    """
    import open_clip

    model = open_clip.create_model(
        teacher.model, pretrained=str(weights), require_pretrained=True
    )
    model.eval().to(device)
    encode: Encoder = model.encode_image
    return encode, teacher_preprocess(teacher)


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
