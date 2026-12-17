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
from typing import Any

from eegdec.config import ConfigError, PathsConfig, ThingsEEG2Config, load_config
from eegdec.data import things_eeg2
from eegdec.data.manifest import (
    Manifest,
    build_manifest,
    verify_files,
    write_manifest,
)
from eegdec.data.things_eeg2 import Partition, load_things_eeg2

DEFAULT_MANIFEST = Path("datasets.lock.yaml")
DEFAULT_DATA_CONFIG = Path("configs/data/things_eeg2.yaml")
DEFAULT_CONTRASTIVE_CONFIG = Path("configs/contrastive/mlp.yaml")
DEFAULT_PRETRAIN_CONFIG = Path("configs/pretrain/masked.yaml")
DEFAULT_RECONSTRUCT_CONFIG = Path("configs/reconstruct/unclip.yaml")

Handler = Callable[[argparse.Namespace], int]


def main(
    argv: Sequence[str] | None = None,
    *,
    after_checkpoint: Callable[[], None] | None = None,
) -> int:
    """Run the command line and return the exit status.

    `after_checkpoint` runs after every checkpoint that training writes; the
    Modal app passes a Volume commit, so a preempted run can resume.
    """
    args = _parser().parse_args(argv)
    args.after_checkpoint = after_checkpoint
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
    pack = embed_commands.add_parser(
        "pack",
        help="check the THINGS-EEG2 images and resize them for CLIP ViT-L/14",
    )
    _add_partition_option(pack, "pack")
    pack.add_argument(
        "--workers",
        type=int,
        default=8,
        help="threads decoding images (default: 8)",
    )
    _add_manifest_option(pack)
    pack.set_defaults(handler=_embed_pack)
    images = embed_commands.add_parser(
        "images", help="CLIP ViT-L/14 embeddings of the packed images"
    )
    _add_partition_option(images, "embed")
    images.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="device for the image encoder (default: auto)",
    )
    images.add_argument("--batch-size", type=int, default=64)
    images.set_defaults(handler=_embed_images)

    train = commands.add_parser("train", help="train decoders")
    train_commands = train.add_subparsers(required=True, metavar="model")
    contrastive = train_commands.add_parser(
        "contrastive",
        help="an EEG encoder trained against the CLIP image embeddings",
    )
    _add_contrastive_options(contrastive, "training")
    contrastive.set_defaults(handler=_train_contrastive)
    pooled = train_commands.add_parser(
        "pooled",
        help="one contrastive encoder trained on several participants' trials",
    )
    _add_subjects_option(pooled)
    _add_run_options(pooled, "training")
    pooled.set_defaults(handler=_train_pooled)
    pretrain = train_commands.add_parser(
        "pretrain",
        help="pretrain the Transformer's trunk by reconstructing hidden EEG patches",
    )
    pretrain.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_PRETRAIN_CONFIG,
        help=f"pretraining config (default: {DEFAULT_PRETRAIN_CONFIG})",
    )
    pretrain.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="device for pretraining (default: auto)",
    )
    pretrain.add_argument(
        "--data-config",
        type=Path,
        default=DEFAULT_DATA_CONFIG,
        help=f"data config (default: {DEFAULT_DATA_CONFIG})",
    )
    _add_manifest_option(pretrain)
    pretrain.set_defaults(handler=_train_pretrain)

    evaluate = commands.add_parser(
        "evaluate", help="score trained decoders on the test partition"
    )
    evaluate_commands = evaluate.add_subparsers(required=True, metavar="model")
    scored = evaluate_commands.add_parser(
        "contrastive",
        help="200-way retrieval by the best encoder of a contrastive run",
    )
    _add_contrastive_options(scored, "scoring")
    scored.set_defaults(handler=_evaluate_contrastive)
    curve = evaluate_commands.add_parser(
        "repetitions",
        help="test accuracy of a contrastive run against repetitions averaged",
    )
    _add_contrastive_options(curve, "scoring")
    curve.set_defaults(handler=_repetition_curve)
    transfer = evaluate_commands.add_parser(
        "transfer",
        help="one participant's encoder scored on another participant's test EEG",
    )
    transfer.add_argument(
        "--encoder-subject",
        type=int,
        required=True,
        help="the participant whose trained encoder is scored",
    )
    _add_contrastive_options(transfer, "scoring")
    transfer.set_defaults(handler=_evaluate_transfer)
    pooled_scored = evaluate_commands.add_parser(
        "pooled",
        help="a pooled encoder scored on one participant's test EEG",
    )
    _add_subjects_option(pooled_scored)
    _add_contrastive_options(pooled_scored, "scoring")
    pooled_scored.set_defaults(handler=_evaluate_pooled)

    reconstruct = commands.add_parser(
        "reconstruct", help="generate images from decoded EEG with Stable unCLIP"
    )
    reconstruct_commands = reconstruct.add_subparsers(required=True, metavar="what")
    decoded = reconstruct_commands.add_parser(
        "decoded", help="images from one participant's decoded test EEG"
    )
    decoded.add_argument("--subject", type=int, required=True)
    _add_reconstruct_options(decoded)
    decoded.set_defaults(handler=_reconstruct_decoded)
    ceiling = reconstruct_commands.add_parser(
        "ceiling", help="images from the true embeddings of the test images"
    )
    _add_reconstruct_options(ceiling)
    ceiling.set_defaults(handler=_reconstruct_ceiling)
    grid = reconstruct_commands.add_parser(
        "grid", help="seen images beside both reconstructions, for one participant"
    )
    grid.add_argument("--subject", type=int, required=True)
    grid.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RECONSTRUCT_CONFIG,
        help=f"reconstruction config (default: {DEFAULT_RECONSTRUCT_CONFIG})",
    )
    grid.set_defaults(handler=_reconstruct_grid)
    return parser


def _add_reconstruct_options(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_RECONSTRUCT_CONFIG,
        help=f"reconstruction config (default: {DEFAULT_RECONSTRUCT_CONFIG})",
    )
    command.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help="device for decoding and generating (default: auto)",
    )
    command.add_argument(
        "--data-config",
        type=Path,
        default=DEFAULT_DATA_CONFIG,
        help=f"data config (default: {DEFAULT_DATA_CONFIG})",
    )
    _add_manifest_option(command)


def _add_subjects_option(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        required=True,
        help="the participants whose training trials are pooled",
    )


def _add_contrastive_options(command: argparse.ArgumentParser, purpose: str) -> None:
    command.add_argument("--subject", type=int, required=True)
    _add_run_options(command, purpose)


def _add_run_options(command: argparse.ArgumentParser, purpose: str) -> None:
    command.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONTRASTIVE_CONFIG,
        help=f"training config (default: {DEFAULT_CONTRASTIVE_CONFIG})",
    )
    command.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default="auto",
        help=f"device for {purpose} (default: auto)",
    )
    command.add_argument(
        "--data-config",
        type=Path,
        default=DEFAULT_DATA_CONFIG,
        help=f"data config (default: {DEFAULT_DATA_CONFIG})",
    )
    _add_manifest_option(command)


def _add_partition_option(command: argparse.ArgumentParser, verb: str) -> None:
    command.add_argument(
        "--partition",
        choices=["training", "test"],
        action="append",
        help=f"partition to {verb}; repeat for both (default: both)",
    )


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


def _embed_pack(args: argparse.Namespace) -> int:
    # Imported here so the other commands start without loading torch.
    from eegdec import image_embeddings as embeddings

    paths = PathsConfig.from_env()
    root = _data_root(paths)
    manifest = load_config(args.manifest, Manifest)
    partitions: list[Partition] = args.partition or ["training", "test"]
    teacher = embeddings.CLIP_VIT_L_14
    preprocessing = embeddings.teacher_preprocessing(teacher)
    # Every image of every partition is checked before anything is written.
    images = {}
    for partition in partitions:
        start = time.perf_counter()
        total = things_eeg2.PARTITION_SIZES[partition][0]
        images[partition] = embeddings.read_images(
            root,
            manifest,
            partition,
            progress=_progress(f"{partition} images read", total, every=1024),
        )
        _report(f"checked {total} {partition} images", start)
    out_dir = embeddings.pixels_dir(paths.cache_root, teacher)
    written = []
    for partition in partitions:
        image_ids, contents = images.pop(partition)
        start = time.perf_counter()
        pixels = embeddings.pack_images(
            contents,
            preprocessing.resize_crop,
            workers=args.workers,
            progress=_progress(f"{partition} images packed", len(contents), every=1024),
        )
        written += embeddings.save_pixels(out_dir, partition, image_ids, pixels)
        seconds = time.perf_counter() - start
        height, width = pixels.shape[1:3]
        print(
            f"{partition}: {len(image_ids)} images, {height} x {width} pixels, "
            f"{seconds:.0f} s"
        )
    print(f"wrote {len(written)} files to {out_dir}")
    return 0


def _embed_images(args: argparse.Namespace) -> int:
    # Imported here so the other commands start without loading torch.
    from eegdec import image_embeddings as embeddings

    paths = PathsConfig.from_env()
    partitions: list[Partition] = args.partition or ["training", "test"]
    teacher = embeddings.CLIP_VIT_L_14
    # The packed images are loaded and checked before the 1.7 GB of weights.
    # Each part reports its time on stderr, so a slow run shows where it waits.
    packed = {}
    for partition in partitions:
        start = time.perf_counter()
        packed[partition] = embeddings.load_pixels(paths.cache_root, teacher, partition)
        count = len(packed[partition][0])
        _report(f"loaded {count} packed {partition} images", start)
    device = embeddings.pick_device(args.device)
    start = time.perf_counter()
    weights = embeddings.fetch_weights(teacher, paths.cache_root / "huggingface")
    _report("weights ready", start)
    start = time.perf_counter()
    encode = embeddings.build_encoder(teacher, weights, device)
    _report(f"model on {device.type}", start)
    preprocessing = embeddings.teacher_preprocessing(teacher)
    out_dir = embeddings.embeddings_dir(paths.cache_root, teacher)
    written = []
    for partition in partitions:
        image_ids, pixels = packed.pop(partition)
        start = time.perf_counter()
        vectors = embeddings.embed_pixels(
            pixels,
            encode=encode,
            preprocessing=preprocessing,
            device=device,
            batch_size=args.batch_size,
            progress=_progress(f"{partition} images embedded", len(pixels)),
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


def _train_contrastive(args: argparse.Namespace) -> int:
    # Imported here so the other commands start without loading torch.
    from eegdec import contrastive
    from eegdec import image_embeddings as embeddings

    paths = PathsConfig.from_env()
    config = load_config(args.config, contrastive.ContrastiveConfig)
    data_config = load_config(args.data_config, ThingsEEG2Config)
    manifest = load_config(args.manifest, Manifest)
    subject = f"sub-{args.subject:02d}"
    start = time.perf_counter()
    split = load_things_eeg2(
        subject=args.subject,
        partition="training",
        config=data_config,
        data_root=_data_root(paths),
        manifest=manifest,
    )
    image_vectors = embeddings.load_embeddings(
        paths.cache_root, embeddings.CLIP_VIT_L_14, "training", split.image_ids
    )
    _report(f"loaded the training EEG of {subject} and its image embeddings", start)
    device = embeddings.pick_device(args.device)
    run_dir = _contrastive_run_dir(paths, args)
    trunk_path = None
    if config.pretrained is not None:
        trunk_path = (
            paths.runs_root / "pretrain" / config.pretrained / contrastive.TRUNK_FILE
        )
    result = contrastive.train_contrastive(
        split,
        image_vectors,
        config,
        run_dir=run_dir,
        device=device,
        log=_log,
        after_checkpoint=args.after_checkpoint,
        trunk_path=trunk_path,
    )
    best = result.best
    n_way = len(result.validation_concepts)
    print(
        f"{subject}: best epoch {best['epoch']} of {config.epochs}, "
        f"{n_way}-way validation top-1 {best['top1']:.1%} and top-5 "
        f"{best['top5']:.1%} (chance {1 / n_way:.1%} and {5 / n_way:.1%})"
    )
    print(f"wrote the run to {run_dir}")
    return 0


def _train_pretrain(args: argparse.Namespace) -> int:
    # Imported here so the other commands start without loading torch.
    from eegdec import image_embeddings as embeddings
    from eegdec import pretrain

    paths = PathsConfig.from_env()
    config = load_config(args.config, pretrain.PretrainConfig)
    data_config = load_config(args.data_config, ThingsEEG2Config)
    manifest = load_config(args.manifest, Manifest)
    subjects = ", ".join(f"sub-{subject:02d}" for subject in config.subjects)
    start = time.perf_counter()
    splits = [
        load_things_eeg2(
            subject=subject,
            partition="training",
            config=data_config,
            data_root=_data_root(paths),
            manifest=manifest,
        )
        for subject in config.subjects
    ]
    _report(f"loaded the training EEG of {subjects}", start)
    config_path: Path = args.config
    run_dir = paths.runs_root / "pretrain" / config_path.stem
    report = pretrain.pretrain_masked(
        splits,
        config,
        run_dir=run_dir,
        device=embeddings.pick_device(args.device),
        log=_log,
    )
    last = report["epochs"][-1]
    print(
        f"{subjects}: {report['fit_trials']} trials, {report['hidden_patches']} of "
        f"{report['patches']} patches hidden; check loss {last['check_loss']:.3f} "
        f"against {report['zero_loss']:.3f} for predicting zero"
    )
    print(f"wrote the trunk to {run_dir}")
    return 0


def _training_split(
    args: argparse.Namespace, paths: PathsConfig, subject: int
) -> things_eeg2.EEGSplit:
    """A participant's training EEG."""
    start = time.perf_counter()
    split = load_things_eeg2(
        subject=subject,
        partition="training",
        config=load_config(args.data_config, ThingsEEG2Config),
        data_root=_data_root(paths),
        manifest=load_config(args.manifest, Manifest),
    )
    _report(f"loaded the training EEG of sub-{subject:02d}", start)
    return split


def _pooled_subjects(args: argparse.Namespace) -> list[int]:
    subjects: list[int] = sorted(set(args.subjects))
    if len(subjects) < 2:
        raise ConfigError(["error: --subjects needs at least two participants"])
    return subjects


def _train_pooled(args: argparse.Namespace) -> int:
    from eegdec import contrastive, transfer
    from eegdec import image_embeddings as embeddings

    paths = PathsConfig.from_env()
    config = load_config(args.config, contrastive.ContrastiveConfig)
    subjects = _pooled_subjects(args)
    splits = [_training_split(args, paths, subject) for subject in subjects]
    statistics = [
        transfer.fit_statistics(
            split, n_concepts=config.validation_concepts, seed=config.seed
        )
        for split in splits
    ]
    pooled = transfer.pool(splits, statistics)
    image_vectors = embeddings.load_embeddings(
        paths.cache_root, embeddings.CLIP_VIT_L_14, "training", pooled.image_ids
    )
    config_path: Path = args.config
    name = transfer.pooled_name(subjects)
    run_dir = paths.runs_root / "pooled" / config_path.stem / name
    trunk_path = None
    if config.pretrained is not None:
        trunk_path = (
            paths.runs_root / "pretrain" / config.pretrained / contrastive.TRUNK_FILE
        )
    result = contrastive.train_contrastive(
        pooled,
        image_vectors,
        config,
        run_dir=run_dir,
        device=embeddings.pick_device(args.device),
        log=_log,
        after_checkpoint=args.after_checkpoint,
        trunk_path=trunk_path,
    )
    best = result.best
    n_way = len(result.validation_concepts)
    print(
        f"{name}: {pooled.eeg.shape[1]} repetitions per image, best epoch "
        f"{best['epoch']} of {config.epochs}, {n_way}-way validation top-1 "
        f"{best['top1']:.1%} and top-5 {best['top5']:.1%}"
    )
    print(f"wrote the run to {run_dir}")
    return 0


def _score_line(scores: dict[str, Any]) -> str:
    return (
        f"top-1 {scores['top1']:.1%}, top-5 {scores['top5']:.1%}, "
        f"{scores['two_way']:.1%} of two-way comparisons"
    )


def _evaluate_transfer(args: argparse.Namespace) -> int:
    from eegdec import contrastive, transfer
    from eegdec import image_embeddings as embeddings

    paths = PathsConfig.from_env()
    config = load_config(args.config, contrastive.ContrastiveConfig)
    source = transfer.subject_name(args.encoder_subject)
    subject = transfer.subject_name(args.subject)
    split, image_vectors = _test_partition(args, paths)
    device = embeddings.pick_device(args.device)
    config_path: Path = args.config
    encoder, checkpoint = contrastive.load_best_encoder(
        paths.runs_root / "contrastive" / config_path.stem / source,
        config,
        dim=image_vectors.shape[1],
        device=device,
    )
    own = transfer.fit_statistics(
        _training_split(args, paths, args.subject),
        n_concepts=config.validation_concepts,
        seed=config.seed,
    )
    scores = transfer.transfer_scores(encoder, split, image_vectors, own, device=device)
    report = {
        "config": config.model_dump(mode="json"),
        "encoder": {"subject": source, "checkpoint": checkpoint},
        "subject": subject,
        "repetitions_averaged": split.eeg.shape[1],
        **scores,
        "image_ids": list(split.image_ids),
    }
    path = transfer.write_report(
        paths.runs_root / "transfer" / config_path.stem / f"{source}_on_{subject}.json",
        report,
    )
    print(f"{source} on {subject}, as trained: {_score_line(scores['as_trained'])}")
    print(
        f"{source} on {subject}, with {subject}'s input statistics: "
        f"{_score_line(scores['own_statistics'])}"
    )
    print(f"wrote {path}")
    return 0


def _evaluate_pooled(args: argparse.Namespace) -> int:
    from eegdec import contrastive, transfer
    from eegdec import image_embeddings as embeddings

    paths = PathsConfig.from_env()
    config = load_config(args.config, contrastive.ContrastiveConfig)
    name = transfer.pooled_name(_pooled_subjects(args))
    subject = transfer.subject_name(args.subject)
    split, image_vectors = _test_partition(args, paths)
    device = embeddings.pick_device(args.device)
    config_path: Path = args.config
    run_dir = paths.runs_root / "pooled" / config_path.stem / name
    encoder, checkpoint = contrastive.load_best_encoder(
        run_dir, config, dim=image_vectors.shape[1], device=device
    )
    own = transfer.fit_statistics(
        _training_split(args, paths, args.subject),
        n_concepts=config.validation_concepts,
        seed=config.seed,
    )
    scores = transfer.pooled_scores(encoder, split, image_vectors, own, device=device)
    report = {
        "config": config.model_dump(mode="json"),
        "encoder": {"subjects": name, "checkpoint": checkpoint},
        "subject": subject,
        "repetitions_averaged": split.eeg.shape[1],
        "test": scores,
        "image_ids": list(split.image_ids),
    }
    path = transfer.write_report(run_dir / f"test_{subject}.json", report)
    print(f"{name} on {subject}: {_score_line(scores)}")
    print(f"wrote {path}")
    return 0


def _evaluate_contrastive(args: argparse.Namespace) -> int:
    # Imported here so the other commands start without loading torch.
    from eegdec import contrastive
    from eegdec import image_embeddings as embeddings

    paths = PathsConfig.from_env()
    config = load_config(args.config, contrastive.ContrastiveConfig)
    subject = f"sub-{args.subject:02d}"
    split, image_vectors = _test_partition(args, paths)
    run_dir = _contrastive_run_dir(paths, args)
    report = contrastive.evaluate_run(
        run_dir,
        split,
        image_vectors,
        config,
        device=embeddings.pick_device(args.device),
    )
    test = report["test"]
    print(
        f"{subject}: {test['n_way']}-way test top-1 {test['top1']:.1%} and top-5 "
        f"{test['top5']:.1%} (chance {test['chance_top1']:.1%} and "
        f"{test['chance_top5']:.1%}), EEG averaged over "
        f"{test['repetitions_averaged']} repetitions, encoder of epoch "
        f"{report['checkpoint']['epoch']}"
    )
    print(f"wrote {run_dir / contrastive.TEST_REPORT}")
    return 0


def _repetition_curve(args: argparse.Namespace) -> int:
    from eegdec import contrastive
    from eegdec import image_embeddings as embeddings

    paths = PathsConfig.from_env()
    config = load_config(args.config, contrastive.ContrastiveConfig)
    subject = f"sub-{args.subject:02d}"
    split, image_vectors = _test_partition(args, paths)
    run_dir = _contrastive_run_dir(paths, args)
    report = contrastive.repetition_curve_run(
        run_dir,
        split,
        image_vectors,
        config,
        device=embeddings.pick_device(args.device),
    )
    print(
        f"{subject}: {report['n_way']}-way test accuracy against repetitions "
        f"averaged (chance {report['chance_top1']:.1%} and "
        f"{report['chance_top5']:.1%}), encoder of epoch "
        f"{report['checkpoint']['epoch']}"
    )
    # A Markdown table, ready for the documentation.
    print("| Repetitions | Groups | Top-1 | Top-5 |")
    print("|---:|---:|---:|---:|")
    for point in report["curve"]:
        print(
            f"| {point['repetitions']} | {point['groups']} | {point['top1']:.1%} "
            f"| {point['top5']:.1%} |"
        )
    print(f"wrote {run_dir / contrastive.CURVE_REPORT}")
    return 0


def _reconstruct_decoded(args: argparse.Namespace) -> int:
    from eegdec import contrastive, reconstruct
    from eegdec import image_embeddings as embeddings

    paths = PathsConfig.from_env()
    config = load_config(args.config, reconstruct.ReconstructConfig)
    config_path: Path = args.config
    encoder_config = load_config(
        config_path.parent.parent / "contrastive" / f"{config.encoder}.yaml",
        contrastive.ContrastiveConfig,
    )
    subject = f"sub-{args.subject:02d}"
    split, image_vectors = _test_partition(args, paths)
    device = embeddings.pick_device(args.device)
    encoder, checkpoint = contrastive.load_best_encoder(
        paths.runs_root / "contrastive" / config.encoder / subject,
        encoder_config,
        dim=image_vectors.shape[1],
        device=device,
    )
    decoded = reconstruct.decode(encoder, split.eeg, device=device)
    report: dict[str, Any] = {
        "source": "decoded",
        "subject": subject,
        "encoder": {"config": config.encoder, "checkpoint": checkpoint},
        "decoded": reconstruct.identification(decoded, image_vectors),
        "cosine": {
            "between_images": reconstruct.between_images_cosine(image_vectors),
            "decoded_to_own_image": reconstruct.own_image_cosine(
                decoded, image_vectors
            ),
        },
    }
    conditioning = decoded
    if config.align:
        start = time.perf_counter()
        training = load_things_eeg2(
            subject=args.subject,
            partition="training",
            config=load_config(args.data_config, ThingsEEG2Config),
            data_root=_data_root(paths),
            manifest=load_config(args.manifest, Manifest),
        )
        alignment = reconstruct.fit_validation_alignment(
            encoder,
            training,
            embeddings.load_embeddings(
                paths.cache_root,
                embeddings.CLIP_VIT_L_14,
                "training",
                training.image_ids,
            ),
            n_concepts=encoder_config.validation_concepts,
            seed=encoder_config.seed,
            device=device,
        )
        conditioning = reconstruct.align(decoded, alignment)
        _report(f"aligned on the validation concepts of {subject}", start)
        report["aligned"] = reconstruct.identification(conditioning, image_vectors)
        report["cosine"]["aligned_to_own_image"] = reconstruct.own_image_cosine(
            conditioning, image_vectors
        )
    vectors = report["decoded"]
    print(
        f"{subject}: decoded vectors win {vectors['two_way']:.1%} of two-way "
        f"comparisons (chance 50.0%), top-1 {vectors['top1']:.1%}, top-5 "
        f"{vectors['top5']:.1%}"
    )
    return _reconstruct(
        args, paths, config, conditioning, image_vectors, split.image_ids, report
    )


def _reconstruct_ceiling(args: argparse.Namespace) -> int:
    from eegdec import image_embeddings as embeddings
    from eegdec import reconstruct

    paths = PathsConfig.from_env()
    config = load_config(args.config, reconstruct.ReconstructConfig)
    teacher = embeddings.CLIP_VIT_L_14
    image_ids, _ = embeddings.load_pixels(paths.cache_root, teacher, "test")
    image_vectors = embeddings.load_embeddings(
        paths.cache_root, teacher, "test", image_ids
    )
    report = {"source": "ceiling"}
    return _reconstruct(
        args, paths, config, image_vectors, image_vectors, image_ids, report
    )


def _reconstruct(
    args: argparse.Namespace,
    paths: PathsConfig,
    config: Any,
    conditioning: Any,
    image_vectors: Any,
    image_ids: Sequence[str],
    report: dict[str, Any],
) -> int:
    """Generate from `conditioning`, score the images and write the report."""
    import torch

    from eegdec import image_embeddings as embeddings
    from eegdec import reconstruct
    from eegdec.data.splits import select

    device = embeddings.pick_device(args.device)
    teacher = embeddings.CLIP_VIT_L_14
    preprocessing = embeddings.teacher_preprocessing(teacher)
    weights_dir = paths.cache_root / "huggingface"
    config_path: Path = args.config
    root = paths.runs_root / "reconstruct" / config_path.stem
    name = report.get("subject", "ceiling")
    start = time.perf_counter()
    unclip = reconstruct.load_unclip(config, weights_dir, device)
    _report(f"generator on {device.type}", start)

    def measure() -> dict[str, float]:
        start = time.perf_counter()
        ids, pixels = embeddings.load_pixels(paths.cache_root, teacher, "training")
        chosen = set(select(ids, config.scale_images, seed=config.seed))
        rows = [row for row, image_id in enumerate(ids) if image_id in chosen]
        ready = embeddings.normalize_pixels(
            torch.from_numpy(pixels[rows]).to(device), preprocessing
        )
        cached = embeddings.load_embeddings(
            paths.cache_root, teacher, "training", [ids[row] for row in rows]
        )
        scale = reconstruct.measure_scale(unclip.embed, ready, cached)
        _report(f"measured the generator's scale on {len(rows)} images", start)
        return scale

    key = {
        "repo": config.repo,
        "revision": config.revision,
        "half_precision": config.half_precision,
        "scale_images": config.scale_images,
        "seed": config.seed,
    }
    scale = reconstruct.cached_scale(root / reconstruct.SCALE, key, measure)
    encode = embeddings.build_encoder(
        teacher, embeddings.fetch_weights(teacher, weights_dir), device
    )

    def embed_files(files: Sequence[Path]) -> Any:
        pixels = embeddings.pack_images(
            [file.read_bytes() for file in files], preprocessing.resize_crop, workers=2
        )
        return embeddings.embed_pixels(
            pixels, encode=encode, preprocessing=preprocessing, device=device
        )

    result = reconstruct.reconstruct(
        conditioning,
        image_vectors,
        image_ids,
        config,
        directory=root / name,
        generate=unclip.generate,
        embed_files=embed_files,
        norm=scale["norm"],
        log=_log,
        after_batch=args.after_checkpoint,
    )
    report = {
        "config": config.model_dump(mode="json"),
        **report,
        "scale": scale,
        "versions": unclip.versions,
        **result,
        "image_ids": list(image_ids),
    }
    path = reconstruct.write_report(root / name, report)
    scores = result["reconstructed"]
    print(
        f"{name}: {len(image_ids)} reconstructions win {scores['two_way']:.1%} of "
        f"two-way comparisons (chance 50.0%), top-1 {scores['top1']:.1%}, top-5 "
        f"{scores['top5']:.1%}"
    )
    print(f"wrote {path}")
    return 0


def _reconstruct_grid(args: argparse.Namespace) -> int:
    from eegdec import image_embeddings as embeddings
    from eegdec import reconstruct

    paths = PathsConfig.from_env()
    config = load_config(args.config, reconstruct.ReconstructConfig)
    config_path: Path = args.config
    root = paths.runs_root / "reconstruct" / config_path.stem
    seen_ids, seen = embeddings.load_pixels(
        paths.cache_root, embeddings.CLIP_VIT_L_14, "test"
    )
    path = reconstruct.make_grid(
        root / f"sub-{args.subject:02d}",
        root / "ceiling",
        seen_ids,
        seen,
        n_images=config.grid_images,
        seed=config.seed,
    )
    print(f"wrote {path}; it shows THINGS images, so it must not be published")
    return 0


def _test_partition(
    args: argparse.Namespace, paths: PathsConfig
) -> tuple[things_eeg2.EEGSplit, Any]:
    """A participant's test EEG and the CLIP vectors of its images."""
    from eegdec import image_embeddings as embeddings

    data_config = load_config(args.data_config, ThingsEEG2Config)
    manifest = load_config(args.manifest, Manifest)
    start = time.perf_counter()
    split = load_things_eeg2(
        subject=args.subject,
        partition="test",
        config=data_config,
        data_root=_data_root(paths),
        manifest=manifest,
    )
    image_vectors = embeddings.load_embeddings(
        paths.cache_root, embeddings.CLIP_VIT_L_14, "test", split.image_ids
    )
    subject = f"sub-{args.subject:02d}"
    _report(f"loaded the test EEG of {subject} and its image embeddings", start)
    return split, image_vectors


def _contrastive_run_dir(paths: PathsConfig, args: argparse.Namespace) -> Path:
    """Where a participant's run of a contrastive config lives."""
    config: Path = args.config
    return paths.runs_root / "contrastive" / config.stem / f"sub-{args.subject:02d}"


def _log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _report(what: str, start: float) -> None:
    """A line on stderr saying what is done and how long it took."""
    seconds = time.perf_counter() - start
    print(f"{what} in {seconds:.0f} s", file=sys.stderr, flush=True)


def _progress(what: str, total: int, every: int = 256) -> Callable[[int], None]:
    """A progress line on stderr whenever another `every` items are done."""
    start = time.perf_counter()
    last = 0

    def report(done: int) -> None:
        nonlocal last
        if done // every > last // every or done == total:
            seconds = time.perf_counter() - start
            print(
                f"{what}: {done}/{total} after {seconds:.0f} s",
                file=sys.stderr,
                flush=True,
            )
        last = done

    return report


def _summary(manifest: Manifest) -> str:
    count = len(manifest.files)
    total = sum(record.size for record in manifest.files)
    return f"{count} file{'' if count == 1 else 's'}, {total / 1024**3:.2f} GiB"
