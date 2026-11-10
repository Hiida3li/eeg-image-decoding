"""Fail if git tracks files that must never enter the repository.

EEG recordings, THINGS images, embeddings, checkpoints and secrets live outside
the repository. .gitignore keeps them out of `git add`, but a forced add or an
unexpected file type can still slip through. These tests read the git index, so
they also catch staged files before the commit is made.
"""

import subprocess
from pathlib import Path, PurePosixPath

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Arrays, model weights, archives and raw EEG formats. THINGS stimuli are JPEG
# files whose terms forbid redistribution, so JPEG is excluded too; figures
# are committed as PNG, SVG or PDF.
FORBIDDEN_SUFFIXES = frozenset(
    {
        ".npy", ".npz", ".pkl", ".pickle", ".h5", ".hdf5", ".mat",
        ".pt", ".pth", ".ckpt", ".safetensors", ".onnx",
        ".zip", ".tar", ".gz", ".tgz", ".7z",
        ".fif", ".edf", ".bdf", ".set", ".vhdr", ".vmrk", ".eeg",
        ".jpg", ".jpeg",
    }
)  # fmt: skip
FORBIDDEN_TOP_DIRS = frozenset({"data", "cache", "runs"})
SECRET_NAMES = frozenset({".env", ".modal.toml"})

# Anything larger is almost certainly data or weights, whatever its suffix.
MAX_TRACKED_BYTES = 5 * 1024 * 1024


def forbidden_reason(path: PurePosixPath) -> str | None:
    """Return why a repository-relative path must not be tracked, or None."""
    if path.name in SECRET_NAMES or path.name.startswith(".env."):
        return "secret file"
    if path.parts[0] in FORBIDDEN_TOP_DIRS:
        return f"inside top-level {path.parts[0]}/ (data lives outside the repository)"
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        return f"forbidden file type {path.suffix}"
    return None


def tracked_paths() -> list[PurePosixPath]:
    """List every path in the git index, staged files included."""
    if not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [PurePosixPath(p) for p in result.stdout.split("\0") if p]


def test_no_forbidden_files_are_tracked() -> None:
    problems = [
        f"{path}: {reason}"
        for path in tracked_paths()
        if (reason := forbidden_reason(path)) is not None
    ]
    message = "untrack these with `git rm --cached <path>`:\n" + "\n".join(problems)
    assert not problems, message


def test_no_large_files_are_tracked() -> None:
    problems = []
    for path in tracked_paths():
        file = REPO_ROOT / path
        if file.is_file() and (size := file.stat().st_size) > MAX_TRACKED_BYTES:
            problems.append(f"{path}: {size / 1024**2:.1f} MiB")
    limit_mib = MAX_TRACKED_BYTES // 1024**2
    message = f"files above {limit_mib} MiB are tracked:\n" + "\n".join(problems)
    assert not problems, message


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        "configs/.modal.toml",
        "data/sub-01/preprocessed_eeg_training.npy",
        "runs/nice/seed0/metrics.json",
        "cache/clip_vit_l14.parquet",
        "notebooks/embeddings.NPY",
        "checkpoints/encoder.pt",
        "things/aardvark_01b.jpg",
        "raw/sub-01.vhdr",
        "downloads/sub-01.zip",
    ],
)
def test_forbidden_reason_flags_data_and_secrets(path: str) -> None:
    assert forbidden_reason(PurePosixPath(path)) is not None


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "requirements/dev.lock",
        "src/eegdec/data/things_eeg2.py",
        "tests/data/test_loader.py",
        "docs/figures/erp.png",
    ],
)
def test_forbidden_reason_allows_project_files(path: str) -> None:
    assert forbidden_reason(PurePosixPath(path)) is None
