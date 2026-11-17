"""Tests for the exploration summary, figures and `eegdec explore` command."""

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from eegdec import cli
from eegdec.analysis.exploration import (
    MUTED,
    TEXT_PRIMARY,
    ExplorationSummary,
    plot_evoked_response,
    plot_reliability_over_time,
    save_exploration,
    spread_apart,
    summarize,
)
from eegdec.data.things_eeg2 import EEGSplit

REPO_ROOT = Path(__file__).resolve().parents[1]
CHANNELS = (
    "Pz", "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "P1",
    "P5", "PO7", "PO3", "POz", "PO4", "PO8", "P6", "P2",
)  # fmt: skip
TIMES = -0.2 + np.arange(100) / 100
ONSETS_MS = (-200, 0, 200, 400, 600)
FIGURES = (
    "evoked_response.png",
    "scalp_maps.png",
    "reliability_vs_repetitions.png",
    "reliability_over_time.png",
)


@pytest.fixture(scope="module")
def split() -> EEGSplit:
    """Synthetic test partition of 150 images x 80 repetitions.

    An evoked peak is shared by all images: at 100 ms on Oz and at 140 ms on
    every other channel, so reading the peak from the wrong channel moves it.
    Image-specific signal is present only from 80 to 300 ms; every repetition
    adds fresh noise.
    """
    rng = np.random.default_rng(0)
    latency = np.where(np.array(CHANNELS) == "Oz", 0.1, 0.14)[:, None]
    shared = 2.0 * np.exp(-(((TIMES - latency) / 0.02) ** 2))
    window = ((TIMES >= 0.08) & (TIMES <= 0.3)).astype(float)
    image_signal = 0.5 * rng.standard_normal((150, 1, 17, 1)) * window
    noise = rng.standard_normal((150, 80, 17, 100))
    eeg = (shared + image_signal + noise).astype(np.float32)
    names = tuple(f"{i:05d}_concept/image.jpg" for i in range(150))
    return EEGSplit(
        eeg=eeg,
        image_ids=names,
        concepts=tuple(n.split("/")[0] for n in names),
        channels=CHANNELS,
        times_s=TIMES,
    )


@pytest.fixture(scope="module")
def summary(split: EEGSplit) -> ExplorationSummary:
    return summarize(
        split,
        subject=8,
        partition="test",
        seed=0,
        onsets_ms=ONSETS_MS,
        soa_ms=200,
        n_splits=4,
    )


def test_summary_finds_the_evoked_peak(summary: ExplorationSummary) -> None:
    assert summary.peak_channel == "Oz"
    assert summary.peak_latency_s == pytest.approx(0.1)
    assert summary.n_images == 150


def test_reliability_grows_with_averaging(summary: ExplorationSummary) -> None:
    assert summary.n_averaged == [1, 2, 5, 10, 20, 40]
    assert np.all(np.diff(summary.reliability) > 0)


def test_reliability_over_time_marks_the_informative_window(
    summary: ExplorationSummary,
) -> None:
    over_time = np.asarray(summary.reliability_over_time)
    inside = (TIMES >= 0.1) & (TIMES <= 0.28)
    baseline = TIMES < 0
    # Expected inside at k = 40: 0.25 / (0.25 + 1/40) = 0.91.
    assert over_time[inside].mean() > 0.8
    assert abs(over_time[baseline].mean()) < 0.05


def test_reliability_over_time_averages_to_the_largest_k(
    summary: ExplorationSummary,
) -> None:
    # Both curves use the same seeded splits and average over (channel, time)
    # features, so the time course must average to the k = 40 value.
    assert np.mean(summary.reliability_over_time) == pytest.approx(
        summary.reliability[-1]
    )


def test_figures_and_summary_are_written(
    summary: ExplorationSummary, tmp_path: Path
) -> None:
    written = save_exploration(summary, tmp_path / "sub-08")
    assert sorted(p.name for p in written) == sorted(("summary.json", *FIGURES))
    for name in FIGURES:
        assert (tmp_path / "sub-08" / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    saved = json.loads((tmp_path / "sub-08" / "summary.json").read_text())
    assert saved == asdict(summary)


@pytest.mark.parametrize("plot", [plot_evoked_response, plot_reliability_over_time])
def test_onsets_are_marked_with_this_image_apart(
    summary: ExplorationSummary, plot: Callable[[ExplorationSummary], Figure]
) -> None:
    ax = plot(summary).axes[0]
    # Vertical lines, without the dotted peak marker.
    marks: dict[float, tuple[object, object]] = {}
    for line in ax.get_lines():
        xs = np.asarray(line.get_xdata(), dtype=np.float64)
        if np.ptp(xs) == 0 and line.get_linestyle() != ":":
            marks[float(xs[0])] = (line.get_linestyle(), line.get_color())
    neighbor = ("--", MUTED)
    assert marks == {
        -200: neighbor,
        0: ("-", TEXT_PRIMARY),
        200: neighbor,
        400: neighbor,
        600: neighbor,
    }
    (top,) = ax.child_axes
    assert [label.get_text() for label in top.get_xticklabels()] == [
        "image \u22121",
        "this image",
        "image +1",
        "image +2",
        "image +3",
    ]


def test_evoked_legend_names_the_channels_and_the_peak(
    summary: ExplorationSummary,
) -> None:
    (legend,) = plot_evoked_response(summary).legends
    assert [text.get_text() for text in legend.get_texts()] == [
        "O1",
        "Oz",
        "O2",
        "Oz peak, 100 ms",
    ]


def test_spread_apart_keeps_order_and_minimum_gap() -> None:
    placed = spread_apart(np.array([0.30, 0.0, 0.31, 0.32]), min_gap=0.1)
    assert list(np.argsort(placed)) == [1, 0, 2, 3]
    assert np.all(np.diff(np.sort(placed)) >= 0.1 - 1e-12)
    assert placed.mean() == pytest.approx(np.mean([0.30, 0.0, 0.31, 0.32]))


def test_explore_command_writes_into_the_runs_root(
    split: EEGSplit,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "data").mkdir()
    manifest = tmp_path / "datasets.lock.yaml"
    manifest.write_text("files: []\n", encoding="utf-8")
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("EEGDEC_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setattr(cli, "load_things_eeg2", lambda **kwargs: split)
    status = cli.main(
        [
            "explore",
            "--subject",
            "8",
            "--data-config",
            str(REPO_ROOT / "configs" / "data" / "things_eeg2.yaml"),
            "--manifest",
            str(manifest),
        ]
    )
    assert status == 0
    out_dir = tmp_path / "runs" / "exploration" / "sub-08"
    assert {p.name for p in out_dir.iterdir()} == {"summary.json", *FIGURES}
    saved = json.loads((out_dir / "summary.json").read_text())
    assert (saved["soa_ms"], saved["onsets_ms"]) == (200, [-200, 0, 200, 400, 600])
    output = capsys.readouterr().out
    assert output.startswith("sub-08: Oz peak at 100 ms; reliability k=1: ")
    assert output.endswith(f"wrote 5 files to {out_dir}\n")
