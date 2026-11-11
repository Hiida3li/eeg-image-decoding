"""The `eegdec` command line.

Expected problems, such as an invalid setting or a changed data file, print as
`error:` lines and exit with status 1. Anything else is a bug and keeps its
full traceback.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from eegdec.config import ConfigError, PathsConfig, load_config
from eegdec.data.manifest import (
    Manifest,
    build_manifest,
    verify_files,
    write_manifest,
)

DEFAULT_MANIFEST = Path("datasets.lock.yaml")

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
        command.add_argument(
            "--manifest",
            type=Path,
            default=DEFAULT_MANIFEST,
            help=f"manifest file (default: {DEFAULT_MANIFEST})",
        )
        command.set_defaults(handler=handler)
    return parser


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


def _summary(manifest: Manifest) -> str:
    count = len(manifest.files)
    total = sum(record.size for record in manifest.files)
    return f"{count} file{'' if count == 1 else 's'}, {total / 1024**3:.2f} GiB"
