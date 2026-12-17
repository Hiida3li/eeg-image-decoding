"""Heavy work on Modal: data download, image embedding, checks and training.

Everything runs in Modal containers. A private Modal Volume holds the data
root, the cache and the runs, laid out exactly as on a local machine, so the
same `eegdec` code and the same `datasets.lock.yaml` apply unchanged. Run from
the repository root:

    modal run -m eegdec.cloud                 # fetch, pack, embed, check
    modal run -m eegdec.cloud --task fetch    # one of fetch, pack, embed, check
    modal run --detach -m eegdec.cloud --task train --subject 1
    modal run -m eegdec.cloud --task evaluate --subject 1
    modal run -m eegdec.cloud --task curve --subject 1
    modal run -m eegdec.cloud --task pretrain --config configs/pretrain/masked.yaml
    modal run -m eegdec.cloud --task ceiling --config configs/reconstruct/unclip.yaml
    modal run -m eegdec.cloud --task transfer --subject 1 --other 8

The data come from OSF, found by file name through OSF's public API. Every
file is checked against the manifest as it is written, so the Volume holds
byte for byte the files recorded locally.
"""

import hashlib
import json
import re
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO

import modal
import numpy as np
import numpy.typing as npt

from eegdec.data.manifest import FileRecord, Manifest, sha256_file
from eegdec.data.things_eeg2 import DataError

OpenUrl = Callable[[str], AbstractContextManager[IO[bytes]]]

OSF_API = "https://api.osf.io/v2"
THINGS_EEG2 = PurePosixPath("things_eeg2")
IMAGE_SET = THINGS_EEG2 / "image_set"
PREPROCESSED_EEG = THINGS_EEG2 / "preprocessed_data"
IMAGE_SET_NODE = "y63gw"  # OSF component of the image set
EEG_NODE = "anp5v"  # OSF component of the preprocessed EEG

CHUNK = 1 << 20


@dataclass(frozen=True)
class Source:
    """An OSF file and the place under the data root that its content fills."""

    node: str
    name: str
    target: PurePosixPath  # a file, or for an archive the folder it fills
    flatten: bool = False  # keep only member file names, as `unzip -j` does

    @property
    def is_archive(self) -> bool:
        """Whether the file is a zip archive to unpack."""
        return self.name.endswith(".zip")


def source_of(path: PurePosixPath) -> Source | None:
    """The OSF file that provides a manifest path, or None if none is known."""
    if path.parent == IMAGE_SET and path.name in ("image_metadata.npy", "LICENSE.txt"):
        return Source(IMAGE_SET_NODE, path.name, path)
    for folder in ("training_images", "test_images"):
        if IMAGE_SET / folder in path.parents:
            return Source(IMAGE_SET_NODE, f"{folder}.zip", IMAGE_SET / folder)
    subject = path.parent.name
    if path.parent.parent == PREPROCESSED_EEG and re.fullmatch(r"sub-\d\d", subject):
        return Source(EEG_NODE, f"{subject}.zip", path.parent, flatten=True)
    return None


def plan_sources(manifest: Manifest) -> dict[Source, list[FileRecord]]:
    """Group the manifest's records by the OSF file that provides them."""
    plan: dict[Source, list[FileRecord]] = {}
    unknown = []
    for record in manifest.files:
        source = source_of(PurePosixPath(record.path))
        if source is None:
            unknown.append(f"error: {record.path}: no known OSF source")
        else:
            plan.setdefault(source, []).append(record)
    if unknown:
        raise DataError(unknown)
    return plan


def is_current(root: Path, record: FileRecord) -> bool:
    """Whether the file exists under `root` with the recorded size and hash."""
    path = root / record.path
    return (
        path.is_file()
        and path.stat().st_size == record.size
        and sha256_file(path) == record.sha256
    )


@dataclass(frozen=True)
class OsfFile:
    """A file in an OSF component, as its API lists it."""

    name: str
    size: int
    sha256: str | None
    download: str


def osf_files(node: str, open_url: OpenUrl) -> dict[str, OsfFile]:
    """The files at the top of an OSF component's storage, by name."""
    files = {}
    url: str | None = f"{OSF_API}/nodes/{node}/files/osfstorage/"
    while url:
        with open_url(url) as response:
            page = json.load(response)
        for item in page["data"]:
            attributes = item["attributes"]
            if attributes["kind"] != "file":
                continue
            hashes = (attributes.get("extra") or {}).get("hashes") or {}
            files[attributes["name"]] = OsfFile(
                name=attributes["name"],
                size=int(attributes["size"]),
                sha256=hashes.get("sha256"),
                download=item["links"]["download"],
            )
        url = page["links"].get("next")
    return files


def fetch_things_eeg2(
    root: Path, manifest: Manifest, open_url: OpenUrl, workdir: Path
) -> list[str]:
    """Download what the manifest records and is not yet under `root`.

    Only sources with a missing or changed file are downloaded. Each written
    file must match its manifest record, and an archive must match the
    SHA-256 OSF lists for it, so nothing unrecorded lands under `root`.
    Returns one line per source.
    """
    plan = plan_sources(manifest)
    stale = {
        source: records
        for source, records in plan.items()
        if not all(is_current(root, record) for record in records)
    }
    report = [
        f"{source.name}: {len(records)} files already in place"
        for source, records in plan.items()
        if source not in stale
    ]
    listings: dict[str, dict[str, OsfFile]] = {}
    for source, records in stale.items():
        if source.node not in listings:
            listings[source.node] = osf_files(source.node, open_url)
        osf_file = listings[source.node].get(source.name)
        if osf_file is None:
            raise DataError(
                [f"error: {source.name}: not found in OSF component {source.node}"]
            )
        download = workdir / source.name
        _download(osf_file, download, open_url)
        if source.is_archive:
            _unpack(download, source, records, root)
        else:
            (record,) = records
            with download.open("rb") as file:
                _write_checked(file, root, record)
        download.unlink()
        report.append(f"{source.name}: {len(records)} files written")
    return report


def _download(osf_file: OsfFile, path: Path, open_url: OpenUrl) -> None:
    digest = hashlib.sha256()
    with open_url(osf_file.download) as response, path.open("wb") as out:
        while chunk := response.read(CHUNK):
            digest.update(chunk)
            out.write(chunk)
    if osf_file.sha256 is not None and digest.hexdigest() != osf_file.sha256:
        path.unlink()
        raise DataError(
            [f"error: {osf_file.name}: download differs from OSF's SHA-256"]
        )


def _unpack(
    archive: Path, source: Source, records: Iterable[FileRecord], root: Path
) -> None:
    wanted = {record.path: record for record in records}
    with zipfile.ZipFile(archive) as content:
        for member in content.infolist():
            path = _member_path(member.filename, source)
            if member.is_dir() or path is None or str(path) not in wanted:
                continue
            with content.open(member) as file:
                _write_checked(file, root, wanted.pop(str(path)))
    if wanted:
        raise DataError(
            [f"error: {source.name}: has no file for {path}" for path in sorted(wanted)]
        )


def _member_path(name: str, source: Source) -> PurePosixPath | None:
    """Where an archive member would go under the data root.

    The path is only used when the manifest records it, so members such as
    macOS metadata (`__MACOSX/`) are skipped, and no member can be written
    outside the data root.
    """
    parts = PurePosixPath(name).parts
    if not parts:
        return None
    if source.flatten:
        return source.target / parts[-1]
    if parts[0] == source.target.name:
        parts = parts[1:]
    return source.target.joinpath(*parts) if parts else None


def _write_checked(file: IO[bytes], root: Path, record: FileRecord) -> None:
    """Write a stream to its recorded path, keeping it only if it matches."""
    path = root / record.path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    digest = hashlib.sha256()
    size = 0
    with partial.open("wb") as out:
        while chunk := file.read(CHUNK):
            digest.update(chunk)
            size += len(chunk)
            out.write(chunk)
    if size != record.size or digest.hexdigest() != record.sha256:
        partial.unlink()
        raise DataError([f"error: {record.path}: differs from the manifest"])
    partial.replace(path)


def same_concept_neighbors(
    embeddings: npt.NDArray[np.float32], image_ids: Sequence[str], chunk: int = 1024
) -> int:
    """How many images have a nearest neighbor of their own concept.

    The concept is the folder part of an image id; an image is never its own
    neighbor. Rows are compared by dot product, which for unit vectors is the
    cosine similarity.
    """
    concepts = np.array([image_id.split("/")[0] for image_id in image_ids])
    hits = 0
    for first in range(0, len(embeddings), chunk):
        similarity = embeddings[first : first + chunk] @ embeddings.T
        rows = np.arange(len(similarity))
        similarity[rows, first + rows] = -np.inf
        nearest = concepts[similarity.argmax(axis=1)]
        hits += int((nearest == concepts[first : first + chunk]).sum())
    return hits


# --- Modal app -------------------------------------------------------------

PYTHON = "3.12.16"
UV = "0.13.7"
PROJECT = "/root/project"
VOLUME_MOUNT = "/vol"
PACK_CPUS = 8  # cores for decoding images; Modal's default request is 0.125
EMBED_CPUS = 2  # the GPU container only loads arrays and builds the model
TRAIN_CPUS = 2  # the EEG and the batches live on the GPU
EVALUATE_CPUS = 2  # one pass of 200 queries needs no GPU
# Tasks of the entrypoint that take --subject or --config.
OTHER_TASKS = (
    "pretrain", "train", "evaluate", "curve", "reconstruct", "ceiling", "grid",
    "transfer", "pooled",
)  # fmt: skip
# The cache and the runs sit beside the data root, not inside it, so the
# manifest check of the data root never sees them.
ENVIRONMENT = {
    "EEGDEC_DATA_ROOT": f"{VOLUME_MOUNT}/data",
    "EEGDEC_CACHE_ROOT": f"{VOLUME_MOUNT}/cache",
    "EEGDEC_RUNS_ROOT": f"{VOLUME_MOUNT}/runs",
}


def container_image(lock: str) -> modal.Image:
    """A container with the packages of a pinned lock and this project."""
    return (
        modal.Image.debian_slim(python_version=PYTHON)
        .uv_pip_install(requirements=[lock], uv_version=UV)
        .add_local_file("pyproject.toml", f"{PROJECT}/pyproject.toml", copy=True)
        .add_local_file("README.md", f"{PROJECT}/README.md", copy=True)
        .add_local_dir("src", f"{PROJECT}/src", copy=True, ignore=["**/__pycache__"])
        .add_local_dir(
            "foundations",
            f"{PROJECT}/foundations",
            copy=True,
            ignore=["**/__pycache__"],
        )
        .uv_pip_install(PROJECT, extra_options="--no-deps", uv_version=UV)
        .env(ENVIRONMENT)
        .workdir(PROJECT)
        .add_local_dir("configs", f"{PROJECT}/configs")
        .add_local_file("datasets.lock.yaml", f"{PROJECT}/datasets.lock.yaml")
    )


# The same pinned lock as on the local machine; on Linux it adds the CUDA
# libraries that torch needs.
image = container_image("requirements/dev.lock")
# The same pins plus diffusers, for generating images only.
reconstruct_image = container_image("requirements/reconstruct.lock")
volume = modal.Volume.from_name("eeg-image-decoding", create_if_missing=True)
app = modal.App("eeg-image-decoding", image=image)


def _open_url(url: str) -> AbstractContextManager[IO[bytes]]:
    request = urllib.request.Request(
        url, headers={"User-Agent": "eegdec (THINGS-EEG2 research download)"}
    )
    response: AbstractContextManager[IO[bytes]] = urllib.request.urlopen(
        request, timeout=120
    )
    return response


@app.function(volumes={VOLUME_MOUNT: volume}, timeout=3 * 3600, memory=4096)
def fetch_data() -> None:
    """Download the recorded THINGS-EEG2 files and check the whole data root."""
    from eegdec.cli import main
    from eegdec.config import PathsConfig, load_config

    root = PathsConfig.from_env().data_root
    root.mkdir(parents=True, exist_ok=True)
    manifest = load_config(Path("datasets.lock.yaml"), Manifest)
    with tempfile.TemporaryDirectory() as workdir:
        for line in fetch_things_eeg2(root, manifest, _open_url, Path(workdir)):
            print(line)
    volume.commit()
    if main(["data", "verify"]) != 0:
        raise RuntimeError("the data root does not match the manifest")


@app.function(volumes={VOLUME_MOUNT: volume}, cpu=PACK_CPUS, timeout=3600, memory=16384)
def pack_images() -> None:
    """Check, resize and crop both partitions' images into one array each.

    This reads the 16,740 image files. A CPU container read and checked them
    in about 80 seconds; a GPU container had not got through them after 35
    minutes. So the GPU container only ever reads the two packed arrays.
    """
    from eegdec.cli import main

    status = main(["embed", "pack", "--workers", str(PACK_CPUS)])
    volume.commit()
    if status != 0:
        raise RuntimeError("packing failed")


@app.function(
    volumes={VOLUME_MOUNT: volume},
    gpu="L4",
    cpu=EMBED_CPUS,
    timeout=3600,
    memory=16384,
)
def embed_images() -> None:
    """Embed both packed partitions with CLIP ViT-L/14 on the GPU."""
    import torch

    from eegdec.cli import main

    # Building the model runs on the CPU; let torch use the requested cores.
    torch.set_num_threads(EMBED_CPUS)
    status = main(["embed", "images", "--device", "cuda"])
    volume.commit()
    if status != 0:
        raise RuntimeError("embedding failed")


@app.function(volumes={VOLUME_MOUNT: volume}, timeout=1800, memory=8192)
def check_embeddings() -> None:
    """Print each table's shape and norms, and the nearest-neighbor check."""
    from eegdec.config import PathsConfig
    from eegdec.image_embeddings import CLIP_VIT_L_14, embeddings_dir, load_embeddings

    cache_root = PathsConfig.from_env().cache_root
    directory = embeddings_dir(cache_root, CLIP_VIT_L_14)
    tables = {}
    for partition in ("test", "training"):
        with np.load(directory / f"{partition}.npz") as content:
            image_ids = [str(image_id) for image_id in content["image_ids"]]
        # Loading through the record checks the file's checksum and weights.
        vectors = load_embeddings(cache_root, CLIP_VIT_L_14, partition, image_ids)
        norms = np.linalg.norm(vectors, axis=1)
        print(
            f"{partition}: {vectors.shape}, norms {norms.min():.4f}-{norms.max():.4f}"
        )
        tables[partition] = (vectors, image_ids)
    vectors, image_ids = tables["training"]
    hits = same_concept_neighbors(vectors, image_ids)
    print(
        f"training: same-concept nearest neighbor {hits}/{len(image_ids)} "
        f"= {hits / len(image_ids):.1%}"
    )


@app.function(
    volumes={VOLUME_MOUNT: volume},
    gpu="L4",
    cpu=TRAIN_CPUS,
    timeout=3600,
    memory=16384,
)
def train_contrastive(subject: int, config: str) -> None:
    """Train a contrastive encoder for one participant on the GPU.

    The Volume is committed after every epoch's checkpoint, so when Modal
    preempts the container and restarts the call, training resumes from the
    last finished epoch instead of from the start.
    """
    import torch

    from eegdec.cli import main

    torch.set_num_threads(TRAIN_CPUS)
    status = main(
        [
            "train",
            "contrastive",
            "--subject",
            str(subject),
            "--config",
            config,
            "--device",
            "cuda",
        ],
        after_checkpoint=volume.commit,
    )
    volume.commit()
    if status != 0:
        raise RuntimeError("training failed")


@app.function(
    volumes={VOLUME_MOUNT: volume},
    gpu="L4",
    cpu=TRAIN_CPUS,
    timeout=3600,
    memory=16384,
)
def pretrain_trunk(config: str) -> None:
    """Pretrain the Transformer's trunk on unlabeled EEG on the GPU.

    The trunk is written once, at the end, so a preempted container starts
    the pretraining again from the beginning.
    """
    import torch

    from eegdec.cli import main

    torch.set_num_threads(TRAIN_CPUS)
    status = main(["train", "pretrain", "--config", config, "--device", "cuda"])
    volume.commit()
    if status != 0:
        raise RuntimeError("pretraining failed")


@app.function(
    volumes={VOLUME_MOUNT: volume}, cpu=EVALUATE_CPUS, timeout=600, memory=4096
)
def evaluate_contrastive(subject: int, config: str) -> None:
    """Score a finished run's best encoder on the test partition."""
    from eegdec.cli import main

    status = main(
        [
            "evaluate",
            "contrastive",
            "--subject",
            str(subject),
            "--config",
            config,
            "--device",
            "cpu",
        ]
    )
    volume.commit()
    if status != 0:
        raise RuntimeError("evaluation failed")


@app.function(
    volumes={VOLUME_MOUNT: volume}, cpu=EVALUATE_CPUS, timeout=600, memory=4096
)
def repetition_curve(subject: int, config: str) -> None:
    """A finished run's test accuracy against the repetitions averaged."""
    from eegdec.cli import main

    status = main(
        [
            "evaluate",
            "repetitions",
            "--subject",
            str(subject),
            "--config",
            config,
            "--device",
            "cpu",
        ]
    )
    volume.commit()
    if status != 0:
        raise RuntimeError("the repetition curve failed")


@app.function(
    image=reconstruct_image,
    volumes={VOLUME_MOUNT: volume},
    gpu="L4",
    cpu=TRAIN_CPUS,
    timeout=3 * 3600,
    memory=16384,
)
def reconstruct_images(source: str, subject: int, config: str) -> None:
    """Generate and score images from decoded EEG, or from the true embeddings.

    `source` is "decoded" for one participant or "ceiling". The Volume is
    committed after every batch of images, and images already there are kept,
    so a preempted container continues instead of starting again.
    """
    import torch

    from eegdec.cli import main

    torch.set_num_threads(TRAIN_CPUS)
    command = ["reconstruct", "ceiling"]
    if source == "decoded":
        command = ["reconstruct", "decoded", "--subject", str(subject)]
    status = main(
        [*command, "--config", config, "--device", "cuda"],
        after_checkpoint=volume.commit,
    )
    volume.commit()
    if status != 0:
        raise RuntimeError("reconstruction failed")


@app.function(
    volumes={VOLUME_MOUNT: volume}, cpu=EVALUATE_CPUS, timeout=600, memory=4096
)
def reconstruction_grid(subject: int, config: str) -> None:
    """One image of seen test images beside both of their reconstructions."""
    from eegdec.cli import main

    status = main(
        ["reconstruct", "grid", "--subject", str(subject), "--config", config]
    )
    volume.commit()
    if status != 0:
        raise RuntimeError("the grid failed")


@app.function(
    volumes={VOLUME_MOUNT: volume}, cpu=EVALUATE_CPUS, timeout=1800, memory=8192
)
def transfer_between(first: int, second: int, config: str) -> None:
    """Score each participant's encoder on both participants' test EEG.

    The two scores of an encoder on its own participant repeat its recorded
    test accuracy; they are there so every comparison is between rankings of
    the same test images.
    """
    from eegdec.cli import main

    for encoder_subject in (first, second):
        for subject in (first, second):
            status = main(
                [
                    "evaluate",
                    "transfer",
                    "--encoder-subject",
                    str(encoder_subject),
                    "--subject",
                    str(subject),
                    "--config",
                    config,
                    "--device",
                    "cpu",
                ]
            )
            if status != 0:
                raise RuntimeError("scoring the transfer failed")
    volume.commit()


@app.function(
    volumes={VOLUME_MOUNT: volume},
    gpu="L4",
    cpu=TRAIN_CPUS,
    timeout=2 * 3600,
    memory=16384,
)
def train_pooled(first: int, second: int, config: str) -> None:
    """Train one encoder on two participants' trials and score it on each.

    As for one participant, the Volume is committed after every epoch's
    checkpoint, so a preempted container resumes.
    """
    import torch

    from eegdec.cli import main

    torch.set_num_threads(TRAIN_CPUS)
    subjects = ["--subjects", str(first), str(second)]
    options = ["--config", config, "--device", "cuda"]
    status = main(
        ["train", "pooled", *subjects, *options], after_checkpoint=volume.commit
    )
    volume.commit()
    if status != 0:
        raise RuntimeError("pooled training failed")
    for subject in (first, second):
        scored = ["evaluate", "pooled", *subjects, "--subject", str(subject)]
        if main([*scored, *options]) != 0:
            raise RuntimeError("scoring the pooled encoder failed")
    volume.commit()


@app.local_entrypoint()
def run(
    task: str = "all",
    subject: int = 1,
    config: str = "configs/contrastive/mlp.yaml",
    other: int = 0,
) -> None:
    """Run one task; without --task, fetch, pack, embed and check run in order.

    train, evaluate and curve use --subject and --config, a contrastive config
    inside the repository; pretrain uses --config only, a pretraining config.
    reconstruct and grid use --subject and --config, a reconstruction config;
    ceiling uses --config only. transfer and pooled use --subject, --other (a
    second participant) and --config, a contrastive config.
    """
    tasks = {
        "fetch": fetch_data,
        "pack": pack_images,
        "embed": embed_images,
        "check": check_embeddings,
    }
    if task == "pretrain":
        pretrain_trunk.remote(config)
        return
    if task == "train":
        train_contrastive.remote(subject, config)
        return
    if task == "evaluate":
        evaluate_contrastive.remote(subject, config)
        return
    if task == "curve":
        repetition_curve.remote(subject, config)
        return
    if task in ("reconstruct", "ceiling"):
        source = "decoded" if task == "reconstruct" else "ceiling"
        reconstruct_images.remote(source, subject, config)
        return
    if task == "grid":
        reconstruction_grid.remote(subject, config)
        return
    if task in ("transfer", "pooled"):
        if other in (0, subject):
            raise SystemExit(
                f"error: --task {task} needs --other, a second participant"
            )
        both = transfer_between if task == "transfer" else train_pooled
        both.remote(subject, other, config)
        return
    if task != "all" and task not in tasks:
        names = ", ".join([*tasks, *OTHER_TASKS])
        raise SystemExit(f"error: --task must be all or one of {names}")
    for name, function in tasks.items():
        if task in ("all", name):
            function.remote()
