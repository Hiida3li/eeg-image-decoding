"""The `eegdec` command line.

Expected problems, such as an invalid setting or a changed data file, print as
`error:` lines and exit with status 1. Anything else is a bug and keeps its
full traceback.
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from eegdec.config import ConfigError, PathsConfig, ThingsEEG2Config, load_config
from eegdec.data.manifest import (
    Manifest,
    build_manifest,
    verify_files,
    write_manifest,
)
from eegdec.data.things_eeg2 import Partition, load_things_eeg2

DEFAULT_MANIFEST = Path("datasets.lock.yaml")
DEFAULT_DATA_CONFIG = Path("configs/data/things_eeg2.yaml")

Handler = Callable[[argparse.Namespace], int]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return the exit status."""
    args = _parser().parse_args(argv)
    handler: Handler = args.handler
    try:
        return handler(args)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eegdec")
    commands = parser.add_subparsers(required=True, metavar="command")
    data = commands.add_parser("data", help="record and check the dataset files")
    data_commands = data.add_subparsers(required=True, metavar="action")
    for name, handler, help_text in [
        ("manifest", _data_manifest, "record checksums of all data files"),
        ("verify", _data_verify, "check the data files against the manifest"),
    ]:
        command = data_commands.add_parser(name, help=help_text)
        _add_manifest_option(command)
        command.set_defaults(handler=handler)

    explore = commands.add_parser(
        "explore", help="evoked response and reliability figures for one subject"
    )
    explore.add_argument("--subject", type=int, required=True)
    explore.add_argument("--seed", type=int, default=0, help="seed for split halves")
    explore.add_argument(
        "--data-config",
        type=Path,
        default=DEFAULT_DATA_CONFIG,
        help=f"data config (default: {DEFAULT_DATA_CONFIG})",
    )
    _add_manifest_option(explore)
    explore.set_defaults(handler=_explore)

    embed = commands.add_parser("embed", help="compute and cache embeddings")
    embed_commands = embed.add_subparsers(required=True, metavar="what")
    images = embed_commands.add_parser(
        "images", help="CLIP ViT-L/14 embeddings of the THINGS-EEG2 images"
    )
    images.add_argument(
        "--partition",
        choices=["training", "test"],
        action="append",
        help="partition to embed; repeat for both (default: both)",
    )
    images.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="device for the image encoder (default: auto)",
    )
    images.add_argument("--batch-size", type=int, default=64)
    _add_manifest_option(images)
    images.set_defaults(handler=_embed_images)
    return parser


def _add_manifest_option(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"manifest file (default: {DEFAULT_MANIFEST})",
    )


def _data_root(paths: PathsConfig) -> Path:
    if not paths.data_root.is_dir():
        raise ConfigError(
            [
                f"error: data root {paths.data_root} does not exist; "
                "create it and download the data, or set EEGDEC_DATA_ROOT"
            ]
        )
    return paths.data_root


def _data_manifest(args: argparse.Namespace) -> int:
    paths = PathsConfig.from_env()
    root = _data_root(paths)
    manifest = build_manifest(root, exclude=[paths.cache_root])
    if not manifest.files:
        raise ConfigError([f"error: no data files found under {root}"])
    write_manifest(manifest, args.manifest)
    print(f"wrote {args.manifest}: {_summary(manifest)} under {root}")
    return 0


def _data_verify(args: argparse.Namespace) -> int:
    paths = PathsConfig.from_env()
    root = _data_root(paths)
    manifest = load_config(args.manifest, Manifest)
    problems = verify_files(root, manifest, exclude=[paths.cache_root])
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(f"ok: {_summary(manifest)} match {args.manifest}")
    return 0


def _explore(args: argparse.Namespace) -> int:
    # Imported here so the data commands start without loading MNE and matplotlib.
    from eegdec.analysis.exploration import save_exploration, summarize

    paths = PathsConfig.from_env()
    config = load_config(args.data_config, ThingsEEG2Config)
    manifest = load_config(args.manifest, Manifest)
    split = load_things_eeg2(
        subject=args.subject,
        partition="test",
        config=config,
        data_root=_data_root(paths),
        manifest=manifest,
    )
    summary = summarize(
        split,
        subject=args.subject,
        partition="test",
        seed=args.seed,
        onsets_ms=config.stimulus_onsets_ms(),
        soa_ms=config.soa_ms,
    )
    out_dir = paths.runs_root / "exploration" / f"sub-{args.subject:02d}"
    written = save_exploration(summary, out_dir)
    curve = "  ".join(
        f"k={k}: {r:.3f}"
        for k, r in zip(summary.n_averaged, summary.reliability, strict=True)
    )
    print(
        f"sub-{args.subject:02d}: {summary.peak_channel} peak at "
        f"{1000 * summary.peak_latency_s:.0f} ms; reliability {curve}"
    )
    print(f"wrote {len(written)} files to {out_dir}")
    return 0


def _embed_images(args: argparse.Namespace) -> int:
    # Imported here so the other commands start without loading torch.
    from eegdec import image_embeddings as embeddings

    paths = PathsConfig.from_env()
    root = _data_root(paths)
    manifest = load_config(args.manifest, Manifest)
    partitions: list[Partition] = args.partition or ["training", "test"]
    # Every image is checked before the 1.7 GB of weights are loaded. Each
    # part reports its time on stderr, so a slow run shows where it waits.
    images = {}
    for partition in partitions:
        start = time.perf_counter()
        images[partition] = embeddings.read_images(root, manifest, partition)
        count = len(images[partition][0])
        _report(f"checked {count} {partition} images", start)
    teacher = embeddings.CLIP_VIT_L_14
    device = embeddings.pick_device(args.device)
    start = time.perf_counter()
    weights = embeddings.fetch_weights(teacher, paths.cache_root / "huggingface")
    _report("weights ready", start)
    start = time.perf_counter()
    encode, preprocess = embeddings.build_encoder(teacher, weights, device)
    _report(f"model on {device.type}", start)
    out_dir = embeddings.embeddings_dir(paths.cache_root, teacher)
    written = []
    for partition in partitions:
        image_ids, contents = images[partition]
        start = time.perf_counter()
        vectors = embeddings.embed_images(
            contents,
            encode=encode,
            preprocess=preprocess,
            device=device,
            batch_size=args.batch_size,
            progress=_progress(partition, len(contents)),
        )
        written += embeddings.save_embeddings(
            out_dir,
            partition,
            image_ids,
            vectors,
            embeddings.teacher_info(teacher, device),
        )
        seconds = time.perf_counter() - start
        print(
            f"{partition}: {vectors.shape[0]} images, {vectors.shape[1]} dimensions, "
            f"{seconds:.0f} s on {device.type}"
        )
    print(f"wrote {len(written)} files to {out_dir}")
    return 0


def _report(what: str, start: float) -> None:
    """A line on stderr saying what is done and how long it took."""
    seconds = time.perf_counter() - start
    print(f"{what} in {seconds:.0f} s", file=sys.stderr, flush=True)


def _progress(partition: str, total: int, every: int = 256) -> Callable[[int], None]:
    """A progress line on stderr whenever another `every` images are done."""
    start = time.perf_counter()
    last = 0

    def report(done: int) -> None:
        nonlocal last
        if done // every > last // every or done == total:
            seconds = time.perf_counter() - start
            print(
                f"{partition}: {done}/{total} after {seconds:.0f} s",
                file=sys.stderr,
                flush=True,
            )
        last = done

    return report


def _summary(manifest: Manifest) -> str:
    count = len(manifest.files)
    total = sum(record.size for record in manifest.files)
    return f"{count} file{'' if count == 1 else 's'}, {total / 1024**3:.2f} GiB"
