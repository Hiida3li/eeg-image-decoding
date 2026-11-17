"""Exploration of one participant: is there a reliable, stimulus-locked response?

Four views of one partition: the evoked response over the occipital channels,
scalp maps of that response at chosen latencies, split-half reliability against
the number of averaged repetitions, and reliability at each time point. The
numbers are computed once (`summarize`) and saved as JSON next to the figures,
and every figure is drawn from that summary, so figures can be redrawn without
the EEG.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mne
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from eegdec.analysis.erp import evoked_response, peak_latency, split_half_reliability
from eegdec.data.things_eeg2 import EEGSplit

OCCIPITAL = ("O1", "Oz", "O2")
PEAK_CHANNEL = "Oz"
PEAK_WINDOW_S = (0.05, 0.25)
MAP_TIMES_S = (0.1, 0.12, 0.2, 0.3)
N_AVERAGED = (1, 2, 5, 10, 20, 40)

# Three categorical colors that stay distinguishable under color-vision
# deficiency; lines also carry direct labels, so color is never the only cue.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
GRID_COLOR = "#e4e3df"
# Scalp positions from the template head; channel names follow the 10-05 system.
MONTAGE = "colin27_1005"


@dataclass(frozen=True)
class ExplorationSummary:
    """Every number behind the exploration figures, in JSON-ready types."""

    subject: int
    partition: str
    seed: int
    n_splits: int
    n_images: int
    channels: list[str]
    times_s: list[float]
    soa_ms: int  # interval between image onsets
    onsets_ms: list[int]  # image onsets in the window; 0 is this trial's image
    evoked_mean: list[list[float]]  # channels x times
    evoked_sem: list[list[float]]  # standard error across images
    peak_channel: str
    peak_latency_s: float
    n_averaged: list[int]
    reliability: list[float]  # one value per entry of n_averaged
    reliability_over_time: list[float]  # per time point, at max(n_averaged)


def summarize(
    split: EEGSplit,
    *,
    subject: int,
    partition: str,
    seed: int,
    onsets_ms: Sequence[int],
    soa_ms: int,
    n_splits: int = 10,
    n_averaged: tuple[int, ...] = N_AVERAGED,
) -> ExplorationSummary:
    """Compute the evoked response, its peak and the reliability curves."""
    evoked = evoked_response(split.eeg)
    peak_index = split.channels.index(PEAK_CHANNEL)
    k_max = max(n_averaged)
    over_time = [
        float(
            split_half_reliability(
                split.eeg[..., t : t + 1], [k_max], seed=seed, n_splits=n_splits
            )[0]
        )
        for t in range(split.eeg.shape[-1])
    ]
    reliability = split_half_reliability(
        split.eeg, list(n_averaged), seed=seed, n_splits=n_splits
    )
    return ExplorationSummary(
        subject=subject,
        partition=partition,
        seed=seed,
        n_splits=n_splits,
        n_images=split.eeg.shape[0],
        channels=list(split.channels),
        times_s=split.times_s.tolist(),
        soa_ms=soa_ms,
        onsets_ms=list(onsets_ms),
        evoked_mean=evoked.mean.tolist(),
        evoked_sem=evoked.sem.tolist(),
        peak_channel=PEAK_CHANNEL,
        peak_latency_s=peak_latency(
            split.times_s, evoked.mean[peak_index], PEAK_WINDOW_S
        ),
        n_averaged=list(n_averaged),
        reliability=reliability.tolist(),
        reliability_over_time=over_time,
    )


def save_exploration(summary: ExplorationSummary, out_dir: Path) -> list[Path]:
    """Write the summary as JSON and each figure as PNG; return the paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    written = [summary_path]
    figures = {
        "evoked_response": plot_evoked_response(summary),
        "scalp_maps": plot_scalp_maps(summary),
        "reliability_vs_repetitions": plot_reliability(summary),
        "reliability_over_time": plot_reliability_over_time(summary),
    }
    for name, figure in figures.items():
        path = out_dir / f"{name}.png"
        figure.savefig(path, dpi=200)
        written.append(path)
    return written


def plot_evoked_response(summary: ExplorationSummary) -> Figure:
    """Mean response at the occipital channels, with a band of +-1 SEM."""
    figure = Figure(figsize=(7.0, 3.8), layout="constrained")
    ax = figure.add_subplot()
    times_ms = 1000 * np.asarray(summary.times_s)
    ends = []
    for color, name in zip(SERIES_COLORS, OCCIPITAL, strict=True):
        index = summary.channels.index(name)
        mean = np.asarray(summary.evoked_mean[index])
        sem = np.asarray(summary.evoked_sem[index])
        ax.fill_between(
            times_ms, mean - sem, mean + sem, color=color, alpha=0.2, linewidth=0
        )
        ax.plot(times_ms, mean, color=color, linewidth=2, label=name)
        ends.append(float(mean[-1]))
    _label_line_ends(ax, float(times_ms[-1]), ends, list(OCCIPITAL))
    _mark_onsets(ax, summary)
    peak_ms = 1000 * summary.peak_latency_s
    ax.axvline(
        peak_ms,
        color=TEXT_SECONDARY,
        linewidth=1,
        linestyle=":",
        label=f"{summary.peak_channel} peak, {peak_ms:.0f} ms",
    )
    # Below the plot: inside it, the response repeats every 200 ms and leaves
    # no empty corner for a legend or label.
    figure.legend(
        loc="outside lower center", ncol=4, frameon=False, labelcolor=TEXT_SECONDARY
    )
    _style(
        ax,
        title=_title(
            summary, f"evoked response, mean ± SEM over {summary.n_images} images"
        ),
        xlabel="Time from image onset (ms)",
        ylabel="Amplitude (whitened, a.u.)",
    )
    return figure


def plot_scalp_maps(summary: ExplorationSummary) -> Figure:
    """Evoked response over the recorded channels at a few latencies."""
    figure = Figure(figsize=(8.0, 2.8), layout="constrained")
    axes = figure.subplots(1, len(MAP_TIMES_S))
    times = np.asarray(summary.times_s)
    mean = np.asarray(summary.evoked_mean)
    indices = [int(np.argmin(np.abs(times - t))) for t in MAP_TIMES_S]
    limit = float(np.abs(mean[:, indices]).max())
    info = mne.create_info(summary.channels, sfreq=1.0, ch_types="eeg")
    info.set_montage(MONTAGE)
    images = []
    for ax, index in zip(axes, indices, strict=True):
        image, _ = mne.viz.plot_topomap(
            mean[:, index],
            info,
            axes=ax,
            show=False,
            cmap="RdBu_r",
            vlim=(-limit, limit),
            contours=0,
            # Color only near the sensors: the channels cover the back of the
            # head, and extending the map over the whole scalp would invent data.
            extrapolate="local",
        )
        images.append(image)
        ax.set_title(f"{1000 * times[index]:.0f} ms", color=TEXT_PRIMARY, fontsize=10)
    # Every map shares one symmetric color scale, so one colorbar serves all.
    colorbar = figure.colorbar(images[-1], ax=axes, shrink=0.8)
    colorbar.set_label("Amplitude (whitened, a.u.)", color=TEXT_SECONDARY)
    figure.suptitle(
        _title(summary, "scalp maps of the evoked response"),
        color=TEXT_PRIMARY,
        fontsize=11,
        x=0.0,
        ha="left",
    )
    return figure


def plot_reliability(summary: ExplorationSummary) -> Figure:
    """Split-half reliability against the number of averaged repetitions."""
    figure = Figure(figsize=(5.0, 3.6), layout="constrained")
    ax = figure.add_subplot()
    ax.plot(
        summary.n_averaged,
        summary.reliability,
        color=SERIES_COLORS[0],
        linewidth=2,
        marker="o",
        markersize=6,
    )
    ax.annotate(
        f"{summary.reliability[-1]:.3f}",
        (summary.n_averaged[-1], summary.reliability[-1]),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    ax.set_xscale("log")
    ax.set_xticks(summary.n_averaged, [str(k) for k in summary.n_averaged])
    low = min(0.0, *summary.reliability)
    high = max(summary.reliability)
    # Headroom above the highest point keeps the value label inside the axes.
    ax.set_ylim(low, high + 0.15 * (high - low))
    _style(
        ax,
        title=_title(summary, "reliability of image-specific responses"),
        xlabel="Repetitions averaged per half (k)",
        ylabel="Split-half correlation across images",
    )
    return figure


def plot_reliability_over_time(summary: ExplorationSummary) -> Figure:
    """Split-half reliability at each time point, at the largest k."""
    figure = Figure(figsize=(7.0, 3.6), layout="constrained")
    ax = figure.add_subplot()
    times_ms = 1000 * np.asarray(summary.times_s)
    ax.plot(
        times_ms, summary.reliability_over_time, color=SERIES_COLORS[0], linewidth=2
    )
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=1)
    _mark_onsets(ax, summary)
    k_max = max(summary.n_averaged)
    _style(
        ax,
        title=_title(summary, f"when image-specific information appears (k = {k_max})"),
        xlabel="Time from image onset (ms)",
        ylabel="Split-half correlation across images",
    )
    return figure


def _title(summary: ExplorationSummary, text: str) -> str:
    return f"sub-{summary.subject:02d}, {summary.partition}: {text}"


def _style(ax: Axes, *, title: str, xlabel: str, ylabel: str) -> None:
    """Recessive axes and grid, so the data carry the contrast."""
    ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)


def _mark_onsets(ax: Axes, summary: ExplorationSummary) -> None:
    """Mark image onsets: this trial's image solid, the other images dashed.

    A top axis names each onset by its place in the sequence relative to this
    image. Sequences held 20 images between blank screens, so the first image
    of a sequence has no predecessor and the last ones lack some successors:
    the marks of the other images hold for most trials, not all.
    """
    labels = []
    for onset in summary.onsets_ms:
        position = onset // summary.soa_ms
        if position == 0:
            ax.axvline(onset, color=TEXT_PRIMARY, linewidth=1.2)
            labels.append("this image")
        else:
            ax.axvline(onset, color=MUTED, linewidth=1, linestyle="--")
            labels.append(f"image {position:+d}".replace("-", "\u2212"))
    top = ax.secondary_xaxis("top")
    top.set_xticks(summary.onsets_ms, labels)
    top.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    for spine in top.spines.values():
        spine.set_visible(False)


def _label_line_ends(ax: Axes, x: float, ys: list[float], labels: list[str]) -> None:
    """Name each line at its right end, nudging labels apart so none overlap."""
    low, high = ax.get_ylim()
    positions = spread_apart(np.asarray(ys), min_gap=0.06 * (high - low))
    for y, label in zip(positions, labels, strict=True):
        ax.annotate(
            label,
            (x, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=TEXT_SECONDARY,
            fontsize=9,
            annotation_clip=False,
        )


def spread_apart(
    values: npt.NDArray[np.floating[Any]], min_gap: float
) -> npt.NDArray[np.float64]:
    """Move values apart until neighbors differ by at least `min_gap`.

    Keeps the original order and the mean position of the group.
    """
    order = np.argsort(values)
    placed = np.asarray(values, dtype=np.float64)[order].copy()
    for i in range(1, placed.size):
        placed[i] = max(placed[i], placed[i - 1] + min_gap)
    placed += np.asarray(values, dtype=np.float64)[order].mean() - placed.mean()
    result = np.empty_like(placed)
    result[order] = placed
    return result
