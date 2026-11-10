"""Check that tests run against the code in this repository.

A non-editable install, or an install made before pyproject.toml changed,
makes every other test silently run against the wrong code. These two tests
catch both cases and say how to fix them.
"""

import tomllib
from pathlib import Path

import eegdec

REPO_ROOT = Path(__file__).resolve().parents[1]
REINSTALL_HINT = "reinstall with: uv pip install -e . --no-deps"


def test_package_is_imported_from_this_repo() -> None:
    package_dir = Path(eegdec.__file__).resolve().parent
    expected_dir = REPO_ROOT / "src" / "eegdec"
    assert package_dir == expected_dir, (
        f"eegdec was imported from {package_dir}, not {expected_dir}; {REINSTALL_HINT}"
    )


def test_installed_version_matches_pyproject() -> None:
    with (REPO_ROOT / "pyproject.toml").open("rb") as file:
        expected_version = tomllib.load(file)["project"]["version"]
    assert eegdec.__version__ == expected_version, (
        f"installed version {eegdec.__version__} != pyproject version "
        f"{expected_version}; {REINSTALL_HINT}"
    )
