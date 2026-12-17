"""Tests that the docs point at files that exist, and that the license is there."""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PAGES = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
ELSEWHERE = re.compile(r"[a-z]+://|#|mailto:")
RESULTS = ("baselines", "contrastive", "encoders", "reconstruction", "participants")


def local_targets(page: Path) -> list[str]:
    """The files of this repository that a page links to."""
    targets = LINK.findall(page.read_text(encoding="utf-8"))
    return [target.split("#")[0] for target in targets if not ELSEWHERE.match(target)]


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_every_local_link_points_at_a_file(page: Path) -> None:
    for target in local_targets(page):
        assert (page.parent / target).exists(), f"{page.name} links to {target}"


def test_the_link_pattern_finds_local_links_only() -> None:
    readme = REPO_ROOT / "README.md"
    targets = local_targets(readme)
    assert "LICENSE" in targets
    assert "docs/data.md" in targets
    assert not [target for target in targets if target.startswith("http")]


def test_the_readme_links_every_results_doc() -> None:
    targets = local_targets(REPO_ROOT / "README.md")
    for name in (*RESULTS, "decisions", "cloud", "data", "things_eeg2_protocol"):
        assert f"docs/{name}.md" in targets, name


def test_the_code_is_under_the_mit_license() -> None:
    text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License\n\nCopyright (c) ")
    assert "Permission is hereby granted, free of charge" in text
