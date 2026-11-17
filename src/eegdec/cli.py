"""The `eegdec` command line.

Expected problems, such as an invalid setting or a changed data file, print as
`error:` lines and exit with status 1. Anything else is a bug and keeps its
full traceback.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from eegdec.config import ConfigError, PathsConfig, ThingsEEG2Config, load_config
from eegdec.data.manifest import (
    Manifest,
    build_manifest,
    verify_files,
    write_manifest,
)
from eegdec.data.things_eeg2 import load_things_eeg2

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


def _summary(manifest: Manifest) -> str:
    count = len(manifest.files)
    total = sum(record.size for record in manifest.files)
    return f"{count} file{'' if count == 1 else 's'}, {total / 1024**3:.2f} GiB"
