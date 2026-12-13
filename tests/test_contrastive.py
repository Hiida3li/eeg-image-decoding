"""Tests for the contrastive EEG encoder, its loss, scoring and training."""

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - the usual PyTorch alias
from pydantic import ValidationError
from torch import Tensor, nn

from eegdec import cli, contrastive
from eegdec import image_embeddings as embeddings
from eegdec.cli import main
from eegdec.config import ConfigError, load_config
from eegdec.contrastive import (
    MAX_LOGIT_SCALE,
    ContrastiveConfig,
    ContrastiveLoss,
    MLPEncoder,
    build_encoder,
    evaluate_run,
    hold_out_concepts,
    input_statistics,
    make_optimizer,
    repetition_curve,
    repetition_curve_run,
    repetition_groups,
    retrieval_accuracy,
    retrieval_ranks,
    shuffle_fit_targets,
    top_k_accuracy,
    train_contrastive,
    trial_batches,
    validation_accuracy,
)
from eegdec.data.things_eeg2 import EEGSplit
from eegdec.encoders import TransformerEncoder, TSConvEncoder

CPU = torch.device("cpu")
REPO_ROOT = Path(__file__).resolve().parents[1]
# Laid out like the THINGS-EEG2 training partition: 10 images per concept.
CONCEPTS = [f"{c:05d}_concept{c}" for c in range(1, 31) for _ in range(10)]
IMAGE_IDS = [f"{concept}/image_{i % 10:02d}.jpg" for i, concept in enumerate(CONCEPTS)]


def unit(rows: Tensor) -> Tensor:
    return F.normalize(rows, dim=-1)


def encoder(n_channels: int = 3, n_times: int = 4, **kwargs: float) -> MLPEncoder:
    torch.manual_seed(0)
    mean = torch.randn(n_channels, n_times)
    scale = torch.rand(n_channels, n_times) + 0.5
    settings = {"hidden": 16, "dim": 8, "dropout": 0.0} | kwargs
    return MLPEncoder(
        mean,
        scale,
        hidden=int(settings["hidden"]),
        dim=int(settings["dim"]),
        dropout=settings["dropout"],
    )


def test_the_encoder_gives_unit_vectors_from_standardized_eeg() -> None:
    model = encoder()
    eeg = torch.randn(5, 3, 4)
    vectors = model(eeg)
    assert vectors.shape == (5, 8)
    torch.testing.assert_close(vectors.norm(dim=1), torch.ones(5))
    standardized = (eeg - model.mean) / model.scale
    torch.testing.assert_close(vectors, unit(model.layers(standardized)))


def test_the_standardization_is_saved_with_the_weights() -> None:
    model = encoder()
    state = model.state_dict()
    assert {"mean", "scale"} <= state.keys()
    restored = MLPEncoder(
        torch.zeros(3, 4), torch.ones(3, 4), hidden=16, dim=8, dropout=0.0
    )
    restored.load_state_dict(state)
    eeg = torch.randn(2, 3, 4)
    torch.testing.assert_close(restored(eeg), model(eeg))


def test_the_encoder_rejects_mismatched_statistics() -> None:
    with pytest.raises(ValueError, match="must both be channels x times"):
        MLPEncoder(torch.zeros(3, 4), torch.ones(4, 3), hidden=4, dim=2, dropout=0.0)


def test_input_statistics_cover_images_and_repetitions() -> None:
    rng = np.random.default_rng(0)
    eeg = rng.normal(size=(6, 4, 3, 5)).astype(np.float32)
    eeg[:, :, 1, 2] = 7.0  # a constant input
    mean, scale = input_statistics(eeg)
    trials = eeg.reshape(24, 3, 5).astype(np.float64)
    np.testing.assert_allclose(mean.numpy(), trials.mean(axis=0), rtol=1e-6)
    expected = trials.std(axis=0)
    expected[1, 2] = 1.0
    np.testing.assert_allclose(scale.numpy(), expected, rtol=1e-6)


def test_the_loss_is_clips_symmetric_cross_entropy() -> None:
    torch.manual_seed(1)
    eeg, images = unit(torch.randn(4, 8)), unit(torch.randn(4, 8))
    loss = ContrastiveLoss()
    logits = (eeg @ images.T).double() / 0.07
    by_rows = -torch.log_softmax(logits, dim=1).diagonal().mean()
    by_columns = -torch.log_softmax(logits, dim=0).diagonal().mean()
    expected = float((by_rows + by_columns) / 2)
    assert loss(eeg, images).item() == pytest.approx(expected, rel=1e-5)
    # Symmetric: swapping the two sides gives the same loss.
    assert loss(images, eeg).item() == pytest.approx(expected, rel=1e-5)


def test_the_loss_rewards_matching_pairs_and_trains_the_temperature() -> None:
    torch.manual_seed(2)
    images = unit(torch.randn(16, 8))
    loss = ContrastiveLoss()
    matched = loss(images, images)
    shuffled = loss(images.flip(0), images)
    assert matched.item() < shuffled.item()
    matched.backward()
    assert loss.log_scale.grad is not None
    assert loss.log_scale.grad.item() != 0.0


def test_the_loss_needs_paired_rows() -> None:
    with pytest.raises(ValueError, match="EEG vectors for"):
        ContrastiveLoss()(torch.zeros(3, 8), torch.zeros(4, 8))


def test_the_temperature_starts_at_clips_value_and_stays_in_bounds() -> None:
    loss = ContrastiveLoss()
    assert loss.temperature() == pytest.approx(0.07)
    with torch.no_grad():
        loss.log_scale.fill_(10.0)
    loss.clamp_()
    assert loss.log_scale.exp().item() == pytest.approx(MAX_LOGIT_SCALE)
    with torch.no_grad():
        loss.log_scale.fill_(-3.0)
    loss.clamp_()
    assert loss.temperature() == pytest.approx(1.0)
    with torch.no_grad():
        loss.log_scale.fill_(math.log(20.0))
    loss.clamp_()
    assert loss.temperature() == pytest.approx(0.05)


def test_top_k_counts_how_many_candidates_beat_the_right_one() -> None:
    candidates = torch.eye(4)
    queries = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],  # right one first
            [0.0, 0.5, 0.9, 0.0],  # second
            [0.0, 0.9, 0.0, 0.8],  # last: rank 3
            [0.1, 0.0, 0.0, 0.2],  # first
        ]
    )
    assert top_k_accuracy(queries, candidates, ks=(1, 2, 4)) == {
        1: 0.5,
        2: 0.75,
        4: 1.0,
    }


def test_ties_count_against_the_right_candidate() -> None:
    queries = torch.ones(5, 3)
    candidates = unit(torch.ones(5, 3))
    assert top_k_accuracy(queries, candidates) == {1: 0.0, 5: 1.0}
    assert top_k_accuracy(queries, candidates, ks=(4,)) == {4: 0.0}


def test_top_k_needs_one_candidate_per_query() -> None:
    with pytest.raises(ValueError, match="queries for"):
        top_k_accuracy(torch.zeros(3, 2), torch.zeros(4, 2))


def test_held_out_concepts_are_whole_and_drawn_one_image_each() -> None:
    holdout = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=0)
    assert len(holdout.concepts) == 5
    assert list(holdout.concepts) == sorted(holdout.concepts)
    held = set(holdout.concepts)
    assert all(CONCEPTS[row] not in held for row in holdout.fit_rows)
    assert len(holdout.fit_rows) == 250
    assert holdout.draws.shape == (10, 5)
    for c, concept in enumerate(holdout.concepts):
        column = holdout.draws[:, c]
        assert {CONCEPTS[row] for row in column} == {concept}
        assert len(set(column.tolist())) == 10
    # Every row is used exactly once: by fitting or by one draw.
    used = sorted([*holdout.fit_rows.tolist(), *holdout.draws.ravel().tolist()])
    assert used == list(range(len(CONCEPTS)))


def test_the_held_out_concepts_depend_only_on_the_seed() -> None:
    first = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=0)
    again = hold_out_concepts(IMAGE_IDS[::-1], CONCEPTS[::-1], n_concepts=5, seed=0)
    assert again.concepts == first.concepts
    other = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=1)
    assert other.concepts != first.concepts


@pytest.mark.parametrize("n_concepts", [0, 30])
def test_holding_out_needs_concepts_on_both_sides(n_concepts: int) -> None:
    with pytest.raises(ValueError, match="cannot hold out"):
        hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=n_concepts, seed=0)


def test_an_epoch_shows_each_trial_once_and_an_image_once_per_batch() -> None:
    rows = np.arange(100, 130, dtype=np.intp)
    batches = trial_batches(rows, 4, 8, np.random.default_rng(0))
    # 30 images per round: three full batches of 8, the last 6 dropped.
    assert len(batches) == 12
    seen = set()
    for batch_rows, repetitions in batches:
        assert len(batch_rows) == 8
        assert len(set(batch_rows.tolist())) == 8
        assert set(repetitions.tolist()) <= {0, 1, 2, 3}
        seen |= set(zip(batch_rows.tolist(), repetitions.tolist(), strict=True))
    assert len(seen) == 12 * 8
    assert {row for row, _ in seen} <= set(rows.tolist())


def test_epochs_differ_but_repeat_from_the_same_seed() -> None:
    rows = np.arange(40, dtype=np.intp)
    first = trial_batches(rows, 4, 8, np.random.default_rng(0))
    again = trial_batches(rows, 4, 8, np.random.default_rng(0))
    other = trial_batches(rows, 4, 8, np.random.default_rng(1))
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(first, again, strict=True))
    assert not all(
        np.array_equal(a[0], b[0]) for a, b in zip(first, other, strict=True)
    )


@pytest.mark.parametrize(("n_rows", "batch_size"), [(10, 1), (5, 8)])
def test_batches_need_at_least_two_images(n_rows: int, batch_size: int) -> None:
    with pytest.raises(ValueError, match="batch"):
        trial_batches(np.arange(n_rows), 4, batch_size, np.random.default_rng(0))


class Flatten(nn.Module):
    """An encoder that returns the flattened EEG as a unit vector."""

    def forward(self, eeg: Tensor) -> Tensor:
        """Unit vectors of the flattened trials."""
        return unit(eeg.flatten(1))


def test_validation_scores_averaged_repetitions_against_their_images() -> None:
    rng = np.random.default_rng(0)
    n_images = 12
    signal = rng.normal(size=(n_images, 2, 3)).astype(np.float32)
    noise = rng.normal(size=(n_images, 1, 2, 3)).astype(np.float32) * 10
    # Opposite noise in the two repetitions: only their average is clean.
    eeg = np.concatenate([signal[:, None] + noise, signal[:, None] - noise], axis=1)
    image_vectors = unit(torch.from_numpy(signal).flatten(1)).numpy()
    draws = np.arange(n_images, dtype=np.intp).reshape(2, 6)
    model = Flatten()
    scores = validation_accuracy(model, eeg, image_vectors, draws, device=CPU)
    assert scores == {1: 1.0, 5: 1.0}
    assert model.training, "validation left the encoder in evaluation mode"
    shuffled = image_vectors[::-1].copy()
    worse = validation_accuracy(model, eeg, shuffled, draws, device=CPU, ks=(1,))
    assert worse[1] < 0.5


SMALL = ContrastiveConfig(
    seed=0,
    validation_concepts=5,
    hidden=32,
    dropout=0.1,
    batch_size=16,
    epochs=12,
    learning_rate=0.01,
    weight_decay=0.001,
)


def learnable_split() -> tuple[EEGSplit, np.ndarray[Any, np.dtype[np.float32]]]:
    """30 concepts x 10 images x 4 repetitions of EEG that encodes the images.

    Each trial is a fixed linear mixture of its image's vector plus noise, so
    an encoder can learn the mapping and apply it to held-out concepts.
    """
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(300, 8))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    signal = vectors @ rng.normal(size=(8, 12))
    eeg = signal[:, None, :] + 0.5 * rng.normal(size=(300, 4, 12))
    split = EEGSplit(
        eeg=eeg.reshape(300, 4, 3, 4).astype(np.float32),
        image_ids=tuple(IMAGE_IDS),
        concepts=tuple(CONCEPTS),
        channels=("O1", "Oz", "O2"),
        times_s=np.arange(4) / 100,
    )
    return split, vectors.astype(np.float32)


def without_times(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k != "seconds"} for r in history]


def test_the_shipped_config_holds_out_200_concepts() -> None:
    path = REPO_ROOT / "configs" / "contrastive" / "mlp.yaml"
    config = load_config(path, ContrastiveConfig)
    assert config.validation_concepts == 200
    assert config.batch_size == 256


@pytest.mark.parametrize(
    "change", [{"dropout": 1.0}, {"batch_size": 1}, {"learning_rate": 0.0}]
)
def test_the_config_rejects_impossible_settings(change: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        ContrastiveConfig.model_validate(SMALL.model_dump() | change)


def test_training_learns_and_writes_the_run(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    lines: list[str] = []
    run_dir = tmp_path / "run"
    result = train_contrastive(
        split, vectors, SMALL, run_dir=run_dir, device=CPU, log=lines.append
    )
    history = result.history
    assert [r["epoch"] for r in history] == list(range(1, 13))
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    # Five held-out concepts: chance is 20% top-1.
    assert result.best["top1"] >= 0.8
    assert result.best["top1"] == max(r["top1"] for r in history)
    assert result.n_fit_images == 250
    assert len(result.validation_concepts) == 5
    assert {p.name for p in run_dir.iterdir()} == {"last.pt", "best.pt", "history.json"}
    report = json.loads((run_dir / "history.json").read_text())
    assert report["validation"]["n_way"] == 5
    assert report["validation"]["draws"] == 10
    assert report["validation"]["chance_top1"] == pytest.approx(0.2)
    assert report["best"]["epoch"] == result.best["epoch"]
    assert report["config"] == SMALL.model_dump(mode="json", exclude_defaults=True)
    assert "shuffle_targets" not in report["config"]
    assert len(lines) == 12
    pattern = (
        r"epoch \d+/12: loss \d+\.\d{3}, validation top-1 \d+\.\d%, "
        r"top-5 \d+\.\d%, temperature \d\.\d{4}, \d+ s"
    )
    assert all(re.fullmatch(pattern, line) for line in lines), lines


def test_held_out_concepts_never_reach_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split, vectors = learnable_split()
    trained_rows: set[int] = set()
    first_batches: list[list[int]] = []
    real_batches = contrastive.trial_batches

    def recording_batches(
        rows: np.ndarray[Any, np.dtype[np.intp]],
        n_repetitions: int,
        batch_size: int,
        rng: np.random.Generator,
    ) -> list[tuple[Any, Any]]:
        batches = real_batches(rows, n_repetitions, batch_size, rng)
        first_batches.append(batches[0][0].tolist())
        for batch_rows, _ in batches:
            trained_rows.update(batch_rows.tolist())
        return batches

    monkeypatch.setattr(contrastive, "trial_batches", recording_batches)
    config = SMALL.model_copy(update={"epochs": 2})
    train_contrastive(
        split, vectors, config, run_dir=tmp_path, device=CPU, log=lambda _: None
    )
    holdout = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=0)
    assert trained_rows
    assert not trained_rows & set(holdout.draws.ravel().tolist())
    assert first_batches[0] != first_batches[1], "every epoch is shuffled alike"
    # The standardization, too, comes from the fitting trials only.
    state = torch.load(tmp_path / "last.pt", weights_only=True)["encoder"]
    mean, scale = input_statistics(split.eeg[holdout.fit_rows])
    torch.testing.assert_close(state["mean"], mean)
    torch.testing.assert_close(state["scale"], scale)


def test_the_best_checkpoint_holds_the_best_epochs_encoder(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    config = SMALL.model_copy(update={"epochs": 6})
    result = train_contrastive(
        split, vectors, config, run_dir=tmp_path, device=CPU, log=lambda _: None
    )
    state = torch.load(tmp_path / "best.pt", weights_only=True)
    assert state["record"] == result.best
    restored = MLPEncoder(
        torch.zeros(3, 4), torch.ones(3, 4), hidden=32, dim=8, dropout=0.1
    )
    restored.load_state_dict(state["encoder"])
    holdout = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=0)
    scores = validation_accuracy(
        restored, split.eeg, vectors, holdout.draws, device=CPU
    )
    assert scores[1] == pytest.approx(result.best["top1"])


class PreemptedError(Exception):
    """Stands in for a preemption."""


def test_a_resumed_run_follows_the_uninterrupted_one(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    config = SMALL.model_copy(update={"epochs": 4})
    straight = train_contrastive(
        split, vectors, config, run_dir=tmp_path / "a", device=CPU, log=lambda _: None
    )
    finished = 0

    def stop_after_two() -> None:
        nonlocal finished
        finished += 1
        # The hook runs once this epoch's checkpoint and history are on disk.
        saved = torch.load(tmp_path / "b" / "last.pt", weights_only=True)
        assert len(saved["history"]) == finished
        report = json.loads((tmp_path / "b" / "history.json").read_text())
        assert len(report["epochs"]) == finished
        if finished == 2:
            raise PreemptedError

    with pytest.raises(PreemptedError):
        train_contrastive(
            split,
            vectors,
            config,
            run_dir=tmp_path / "b",
            device=CPU,
            log=lambda _: None,
            after_checkpoint=stop_after_two,
        )
    lines: list[str] = []
    resumed = train_contrastive(
        split, vectors, config, run_dir=tmp_path / "b", device=CPU, log=lines.append
    )
    assert lines[0] == "resuming after epoch 2 of 4"
    assert len(lines) == 3
    assert without_times(resumed.history) == without_times(straight.history)
    a = torch.load(tmp_path / "a" / "last.pt", weights_only=True)["encoder"]
    b = torch.load(tmp_path / "b" / "last.pt", weights_only=True)["encoder"]
    for name, tensor in a.items():
        torch.testing.assert_close(b[name], tensor, rtol=0, atol=0)


def test_a_finished_run_is_not_trained_again(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    config = SMALL.model_copy(update={"epochs": 2})
    first = train_contrastive(
        split, vectors, config, run_dir=tmp_path, device=CPU, log=lambda _: None
    )
    lines: list[str] = []
    again = train_contrastive(
        split, vectors, config, run_dir=tmp_path, device=CPU, log=lines.append
    )
    assert lines == ["resuming after epoch 2 of 2"]
    assert again.history == first.history
    assert again.best == first.best


def test_training_keeps_the_temperature_within_clips_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split, vectors = learnable_split()

    class TooSharp(ContrastiveLoss):
        def __init__(self) -> None:
            super().__init__(initial_temperature=0.001)

    monkeypatch.setattr(contrastive, "ContrastiveLoss", TooSharp)
    config = SMALL.model_copy(update={"epochs": 1})
    result = train_contrastive(
        split, vectors, config, run_dir=tmp_path, device=CPU, log=lambda _: None
    )
    # A scale of 1000 is clamped to CLIP's 100 after every update; unclamped,
    # a few updates would leave the temperature near its start of 0.001.
    temperature = result.history[0]["temperature"]
    assert 0.01 - 1e-6 <= temperature <= 1.0


def test_the_best_epoch_is_the_first_with_the_highest_top_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    split, vectors = learnable_split()
    scripted = iter([0.2, 0.6, 0.4, 0.6])

    def scripted_scores(*args: Any, **kwargs: Any) -> dict[int, float]:
        top1 = next(scripted)
        return {1: top1, 5: min(1.0, 2 * top1)}

    monkeypatch.setattr(contrastive, "validation_accuracy", scripted_scores)
    config = SMALL.model_copy(update={"epochs": 4})
    result = train_contrastive(
        split, vectors, config, run_dir=tmp_path, device=CPU, log=lambda _: None
    )
    assert result.best["epoch"] == 2
    best = torch.load(tmp_path / "best.pt", weights_only=True)
    assert best["record"]["epoch"] == 2
    report = json.loads((tmp_path / "history.json").read_text())
    assert report["best"]["epoch"] == 2
    assert [r["top1"] for r in report["epochs"]] == [0.2, 0.6, 0.4, 0.6]


def test_a_run_folder_with_other_settings_is_refused(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    config = SMALL.model_copy(update={"epochs": 1})
    train_contrastive(
        split, vectors, config, run_dir=tmp_path, device=CPU, log=lambda _: None
    )
    changed = config.model_copy(update={"hidden": 16})
    with pytest.raises(ConfigError, match="holds a run with other settings"):
        train_contrastive(
            split, vectors, changed, run_dir=tmp_path, device=CPU, log=lambda _: None
        )


def test_the_control_permutes_only_the_fitting_vectors() -> None:
    vectors = np.arange(300 * 8, dtype=np.float32).reshape(300, 8)
    holdout = hold_out_concepts(IMAGE_IDS, CONCEPTS, n_concepts=5, seed=0)
    fit = holdout.fit_rows
    shuffled = shuffle_fit_targets(vectors, fit, seed=0)
    held = holdout.draws.ravel()
    np.testing.assert_array_equal(shuffled[held], vectors[held])
    # The fitting rows hold the same vectors, nearly all in other rows.
    assert sorted(map(tuple, shuffled[fit])) == sorted(map(tuple, vectors[fit]))
    moved = (shuffled[fit] != vectors[fit]).any(axis=1).mean()
    assert moved > 0.95
    np.testing.assert_array_equal(shuffle_fit_targets(vectors, fit, seed=0), shuffled)
    assert not np.array_equal(shuffle_fit_targets(vectors, fit, seed=1), shuffled)


def test_a_shuffled_control_falls_to_chance(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    control = SMALL.model_copy(
        update={"shuffle_targets": True, "validation_concepts": 10}
    )
    result = train_contrastive(
        split, vectors, control, run_dir=tmp_path / "control", device=CPU, log=print
    )
    # Chance is 10% among ten concepts; with the real pairs, the same settings
    # average over 95% across epochs.
    mean_top1 = float(np.mean([r["top1"] for r in result.history]))
    assert mean_top1 < 0.2
    report = json.loads((tmp_path / "control" / "history.json").read_text())
    assert report["config"]["shuffle_targets"] is True
    # A run folder of the real pairs cannot be resumed as the control.
    real = SMALL.model_copy(update={"epochs": 1})
    train_contrastive(
        split, vectors, real, run_dir=tmp_path / "real", device=CPU, log=print
    )
    as_control = real.model_copy(update={"shuffle_targets": True})
    with pytest.raises(ConfigError, match="holds a run with other settings"):
        train_contrastive(
            split, vectors, as_control, run_dir=tmp_path / "real", device=CPU, log=print
        )


def test_training_needs_a_vector_for_every_image(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    with pytest.raises(ValueError, match="299 image vectors for 300 images"):
        train_contrastive(
            split, vectors[:-1], SMALL, run_dir=tmp_path, device=CPU, log=print
        )


def test_weight_decay_spares_biases_and_the_temperature() -> None:
    model = encoder()
    loss = ContrastiveLoss()
    config = SMALL.model_copy(update={"weight_decay": 0.05})
    decayed, spared = make_optimizer(model, loss, config).param_groups
    assert decayed["weight_decay"] == 0.05
    assert spared["weight_decay"] == 0.0
    assert {id(p) for p in decayed["params"]} == {
        id(model.layers[1].weight),
        id(model.layers[4].weight),
    }
    assert id(loss.log_scale) in {id(p) for p in spared["params"]}
    assert len(spared["params"]) == 3


def test_the_command_trains_a_participant_and_reports_the_best_epoch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    split, vectors = learnable_split()
    requests: list[dict[str, Any]] = []

    def fake_loader(**kwargs: Any) -> EEGSplit:
        requests.append(kwargs)
        return split

    def fake_embeddings(
        cache_root: Path,
        teacher: embeddings.Teacher,
        partition: str,
        image_ids: tuple[str, ...],
    ) -> np.ndarray[Any, np.dtype[np.float32]]:
        assert partition == "training"
        assert tuple(image_ids) == split.image_ids
        return vectors

    (tmp_path / "data").mkdir()
    config = tmp_path / "small.yaml"
    settings = SMALL.model_copy(update={"epochs": 3}).model_dump(mode="json")
    config.write_text(json.dumps(settings), encoding="utf-8")
    manifest = tmp_path / "datasets.lock.yaml"
    manifest.write_text("files: []\n", encoding="utf-8")
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("EEGDEC_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setattr(cli, "load_things_eeg2", fake_loader)
    monkeypatch.setattr(embeddings, "load_embeddings", fake_embeddings)
    checkpoints: list[int] = []
    status = main(
        [
            "train",
            "contrastive",
            "--subject",
            "1",
            "--config",
            str(config),
            "--device",
            "cpu",
            "--data-config",
            str(REPO_ROOT / "configs" / "data" / "things_eeg2.yaml"),
            "--manifest",
            str(manifest),
        ],
        after_checkpoint=lambda: checkpoints.append(1),
    )
    assert status == 0
    assert [(r["subject"], r["partition"]) for r in requests] == [(1, "training")]
    assert len(checkpoints) == 3
    out, err = capsys.readouterr()
    run_dir = tmp_path / "runs" / "contrastive" / "small" / "sub-01"
    lines = out.splitlines()
    assert re.fullmatch(
        r"sub-01: best epoch [123] of 3, 5-way validation top-1 \d+\.\d% and "
        r"top-5 \d+\.\d% \(chance 20\.0% and 100\.0%\)",
        lines[0],
    )
    assert lines[1:] == [f"wrote the run to {run_dir}"]
    assert (run_dir / "best.pt").is_file()
    assert err.splitlines()[0].startswith(
        "loaded the training EEG of sub-01 and its image embeddings in "
    )


class OnlyWhenEvaluating(Flatten):
    """Flatten when evaluating; in training mode every trial gives one vector."""

    def forward(self, eeg: Tensor) -> Tensor:
        """The flattened trials, or one shared vector in training mode."""
        if self.training:
            return unit(torch.ones(len(eeg), eeg[0].numel()))
        return super().forward(eeg)


def test_retrieval_averages_every_repetition_in_evaluation_mode() -> None:
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(12, 2, 3)).astype(np.float32)
    first, second = rng.normal(size=(2, 12, 1, 2, 3)).astype(np.float32) * 10
    # Noise that cancels only in the average of all three repetitions.
    noise = np.concatenate([first, second, -(first + second)], axis=1)
    eeg = signal[:, None] + noise
    image_vectors = unit(torch.from_numpy(signal).flatten(1)).numpy()
    model = OnlyWhenEvaluating()
    scores = retrieval_accuracy(model, eeg, image_vectors, device=CPU)
    assert scores == {1: 1.0, 5: 1.0}
    assert model.training, "retrieval left the encoder in evaluation mode"


def test_retrieval_ranks_every_image_of_the_partition() -> None:
    rng = np.random.default_rng(1)
    signal = rng.normal(size=(6, 2, 3)).astype(np.float32)
    # Images i and i + 6 are the same, so each meets a tie it cannot win.
    eeg = np.concatenate([signal, signal])[:, None].repeat(2, axis=1)
    image_vectors = unit(torch.from_numpy(eeg[:, 0]).flatten(1)).numpy()
    scores = retrieval_accuracy(Flatten(), eeg, image_vectors, device=CPU)
    assert scores == {1: 0.0, 5: 1.0}


def held_out_partition(
    split: EEGSplit, config: ContrastiveConfig
) -> tuple[EEGSplit, np.ndarray[Any, np.dtype[np.intp]]]:
    """One image of each held-out concept, laid out like the test partition."""
    holdout = hold_out_concepts(
        split.image_ids,
        split.concepts,
        n_concepts=config.validation_concepts,
        seed=config.seed,
    )
    rows = holdout.draws[0]
    partition = EEGSplit(
        eeg=split.eeg[rows],
        image_ids=tuple(split.image_ids[row] for row in rows),
        concepts=tuple(split.concepts[row] for row in rows),
        channels=split.channels,
        times_s=split.times_s,
    )
    return partition, rows


def test_evaluation_scores_the_best_encoder_and_writes_the_report(
    tmp_path: Path,
) -> None:
    split, vectors = learnable_split()
    run_dir = tmp_path / "run"
    result = train_contrastive(
        split, vectors, SMALL, run_dir=run_dir, device=CPU, log=lambda _: None
    )
    # Scoring must never touch the last epoch's encoder.
    (run_dir / "last.pt").write_bytes(b"not a checkpoint")
    test_split, rows = held_out_partition(split, SMALL)
    report = evaluate_run(run_dir, test_split, vectors[rows], SMALL, device=CPU)

    best = torch.load(run_dir / "best.pt", weights_only=True)
    restored = MLPEncoder(
        torch.zeros(3, 4), torch.ones(3, 4), hidden=32, dim=8, dropout=0.1
    )
    restored.load_state_dict(best["encoder"])
    expected = validation_accuracy(restored, split.eeg, vectors, rows[None], device=CPU)
    assert expected[1] >= 0.6, "the trained encoder should beat 20% chance"
    assert report["test"] == {
        "n_way": 5,
        "repetitions_averaged": 4,
        "top1": expected[1],
        "top5": expected[5],
        "chance_top1": 0.2,
        "chance_top5": 1.0,
    }
    checkpoint = report["checkpoint"]
    assert checkpoint["epoch"] == result.best["epoch"]
    assert checkpoint["validation_top1"] == result.best["top1"]
    digest = hashlib.sha256((run_dir / "best.pt").read_bytes()).hexdigest()
    assert checkpoint["sha256"] == digest
    assert report["config"] == SMALL.model_dump(mode="json", exclude_defaults=True)
    assert json.loads((run_dir / "test.json").read_text()) == report


def test_evaluation_refuses_runs_it_cannot_trust(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    config = SMALL.model_copy(update={"epochs": 3})
    test_split, rows = held_out_partition(split, config)
    run_dir = tmp_path / "run"

    def evaluate(settings: ContrastiveConfig) -> dict[str, Any]:
        return evaluate_run(run_dir, test_split, vectors[rows], settings, device=CPU)

    with pytest.raises(ConfigError, match="no trained run"):
        evaluate(config)

    def stop_after_one() -> None:
        raise PreemptedError

    with pytest.raises(PreemptedError):
        train_contrastive(
            split,
            vectors,
            config,
            run_dir=run_dir,
            device=CPU,
            log=lambda _: None,
            after_checkpoint=stop_after_one,
        )
    with pytest.raises(ConfigError, match="stopped after epoch 1 of 3"):
        evaluate(config)
    train_contrastive(
        split, vectors, config, run_dir=run_dir, device=CPU, log=lambda _: None
    )
    changed = config.model_copy(update={"learning_rate": 0.02})
    with pytest.raises(ConfigError, match="holds a run with other settings"):
        evaluate(changed)
    assert not (run_dir / "test.json").exists()
    assert evaluate(config)["test"]["n_way"] == 5


def test_the_command_scores_a_participants_test_partition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    split, vectors = learnable_split()
    config = SMALL.model_copy(update={"epochs": 3})
    test_split, rows = held_out_partition(split, config)
    test_vectors: np.ndarray[Any, np.dtype[np.float32]] = vectors[rows]
    run_dir = tmp_path / "runs" / "contrastive" / "small" / "sub-08"
    train_contrastive(
        split, vectors, config, run_dir=run_dir, device=CPU, log=lambda _: None
    )
    requests: list[dict[str, Any]] = []

    def fake_loader(**kwargs: Any) -> EEGSplit:
        requests.append(kwargs)
        return test_split

    def fake_embeddings(
        cache_root: Path,
        teacher: embeddings.Teacher,
        partition: str,
        image_ids: tuple[str, ...],
    ) -> np.ndarray[Any, np.dtype[np.float32]]:
        assert partition == "test"
        assert tuple(image_ids) == test_split.image_ids
        return test_vectors

    (tmp_path / "data").mkdir()
    config_path = tmp_path / "small.yaml"
    config_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")
    manifest = tmp_path / "datasets.lock.yaml"
    manifest.write_text("files: []\n", encoding="utf-8")
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("EEGDEC_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setattr(cli, "load_things_eeg2", fake_loader)
    monkeypatch.setattr(embeddings, "load_embeddings", fake_embeddings)
    status = main(
        [
            "evaluate",
            "contrastive",
            "--subject",
            "8",
            "--config",
            str(config_path),
            "--device",
            "cpu",
            "--data-config",
            str(REPO_ROOT / "configs" / "data" / "things_eeg2.yaml"),
            "--manifest",
            str(manifest),
        ]
    )
    assert status == 0
    assert [(r["subject"], r["partition"]) for r in requests] == [(8, "test")]
    out, err = capsys.readouterr()
    report = json.loads((run_dir / "test.json").read_text())
    test = report["test"]
    assert out.splitlines() == [
        f"sub-08: 5-way test top-1 {test['top1']:.1%} and top-5 {test['top5']:.1%} "
        "(chance 20.0% and 100.0%), EEG averaged over 4 repetitions, encoder of "
        f"epoch {report['checkpoint']['epoch']}",
        f"wrote {run_dir / 'test.json'}",
    ]
    assert err.splitlines()[0].startswith(
        "loaded the test EEG of sub-08 and its image embeddings in "
    )


def test_ranks_count_the_candidates_scoring_at_least_as_high() -> None:
    queries = torch.tensor([[1.0, 0, 0], [1.0, 0.2, 0], [0, 0, 1]])
    # Query 1 is closer to candidate 0 than to its own candidate 1.
    assert retrieval_ranks(unit(queries), torch.eye(3)).tolist() == [0, 1, 0]
    tied = retrieval_ranks(unit(torch.ones(3, 2)), unit(torch.ones(3, 2)))
    assert tied.tolist() == [2, 2, 2]


def test_repetition_groups_are_disjoint_and_sorted() -> None:
    groups = repetition_groups(4, 10, 3, np.random.default_rng(0))
    assert groups.shape == (3, 4, 3)
    for image in range(4):
        used = groups[:, image].ravel()
        assert len(set(used.tolist())) == 9
        assert used.min() >= 0
        assert used.max() < 10
        assert (np.diff(groups[:, image], axis=1) > 0).all()
    whole = repetition_groups(4, 10, 10, np.random.default_rng(0))
    assert whole.shape == (1, 4, 10)
    assert (whole[0] == np.arange(10)).all()
    shuffled = repetition_groups(50, 10, 1, np.random.default_rng(0))[:, :, 0]
    assert len({tuple(column) for column in shuffled.T}) > 1


@pytest.mark.parametrize("size", [0, 11])
def test_repetition_groups_reject_impossible_sizes(size: int) -> None:
    with pytest.raises(ValueError, match="cannot group"):
        repetition_groups(4, 10, size, np.random.default_rng(0))


def test_the_curve_rises_with_averaging_and_ends_at_the_full_average() -> None:
    rng = np.random.default_rng(3)
    signal = rng.normal(size=(40, 2, 3)).astype(np.float32)
    noise = rng.normal(size=(40, 8, 2, 3)).astype(np.float32) * 2.5
    eeg = signal[:, None] + noise
    image_vectors = unit(torch.from_numpy(signal).flatten(1)).numpy()
    model = OnlyWhenEvaluating()
    curve = repetition_curve(
        model,
        eeg,
        image_vectors,
        counts=[1, 2, 4, 8],
        rng=np.random.default_rng(0),
        device=CPU,
    )
    assert [point["repetitions"] for point in curve] == [1, 2, 4, 8]
    assert [point["groups"] for point in curve] == [8, 4, 2, 1]
    assert curve[0]["top1"] < curve[2]["top1"] < curve[3]["top1"]
    full = retrieval_accuracy(model, eeg, image_vectors, device=CPU)
    assert (curve[-1]["top1"], curve[-1]["top5"]) == (full[1], full[5])
    assert curve[-1]["top1_sd"] == 0.0
    assert model.training, "the curve left the encoder in evaluation mode"


def test_the_curve_run_reports_every_count_and_each_images_rank(
    tmp_path: Path,
) -> None:
    split, vectors = learnable_split()
    run_dir = tmp_path / "run"
    result = train_contrastive(
        split, vectors, SMALL, run_dir=run_dir, device=CPU, log=lambda _: None
    )
    clean, rows = held_out_partition(split, SMALL)
    # Noise that cancels in the full average, so single repetitions rank badly.
    eeg = clean.eeg.copy()
    swing = np.random.default_rng(5).normal(size=eeg[:, 0].shape) * 50
    eeg[:, 0] += swing.astype(np.float32)
    eeg[:, 1] -= swing.astype(np.float32)
    test_split = EEGSplit(
        eeg=eeg,
        image_ids=clean.image_ids,
        concepts=clean.concepts,
        channels=clean.channels,
        times_s=clean.times_s,
    )
    with pytest.raises(ConfigError, match="no trained run"):
        repetition_curve_run(
            tmp_path / "missing", test_split, vectors[rows], SMALL, device=CPU
        )
    report = repetition_curve_run(run_dir, test_split, vectors[rows], SMALL, device=CPU)
    scored = evaluate_run(run_dir, test_split, vectors[rows], SMALL, device=CPU)
    counts = [point["repetitions"] for point in report["curve"]]
    assert counts == [1, 2, 4]
    assert [point["groups"] for point in report["curve"]] == [4, 2, 1]
    last = report["curve"][-1]
    assert (last["top1"], last["top5"]) == (
        scored["test"]["top1"],
        scored["test"]["top5"],
    )
    ranks = np.array(report["ranks"])
    assert len(ranks) == 5
    assert last["top1"] >= 0.6, "the full average should cancel the noise"
    assert report["curve"][0]["top1"] < last["top1"]
    assert float((ranks < 1).mean()) == last["top1"]
    assert float((ranks < 5).mean()) == last["top5"]
    assert report["image_ids"] == list(test_split.image_ids)
    assert report["checkpoint"]["epoch"] == result.best["epoch"]
    assert (report["n_way"], report["chance_top1"]) == (5, 0.2)
    assert json.loads((run_dir / "repetitions.json").read_text()) == report


def test_the_command_prints_the_curve_as_a_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    split, vectors = learnable_split()
    config = SMALL.model_copy(update={"epochs": 3})
    test_split, rows = held_out_partition(split, config)
    test_vectors: np.ndarray[Any, np.dtype[np.float32]] = vectors[rows]
    run_dir = tmp_path / "runs" / "contrastive" / "small" / "sub-01"
    train_contrastive(
        split, vectors, config, run_dir=run_dir, device=CPU, log=lambda _: None
    )
    partitions: list[str] = []

    def fake_loader(**kwargs: Any) -> EEGSplit:
        partitions.append(kwargs["partition"])
        return test_split

    def fake_embeddings(
        cache_root: Path,
        teacher: embeddings.Teacher,
        partition: str,
        image_ids: tuple[str, ...],
    ) -> np.ndarray[Any, np.dtype[np.float32]]:
        assert partition == "test"
        return test_vectors

    (tmp_path / "data").mkdir()
    config_path = tmp_path / "small.yaml"
    config_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")
    manifest = tmp_path / "datasets.lock.yaml"
    manifest.write_text("files: []\n", encoding="utf-8")
    monkeypatch.setenv("EEGDEC_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("EEGDEC_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setattr(cli, "load_things_eeg2", fake_loader)
    monkeypatch.setattr(embeddings, "load_embeddings", fake_embeddings)
    status = main(
        [
            "evaluate",
            "repetitions",
            "--subject",
            "1",
            "--config",
            str(config_path),
            "--device",
            "cpu",
            "--data-config",
            str(REPO_ROOT / "configs" / "data" / "things_eeg2.yaml"),
            "--manifest",
            str(manifest),
        ]
    )
    assert status == 0
    assert partitions == ["test"]
    out = capsys.readouterr().out.splitlines()
    report = json.loads((run_dir / "repetitions.json").read_text())
    assert out[0].startswith("sub-01: 5-way test accuracy against repetitions")
    assert out[1:3] == [
        "| Repetitions | Groups | Top-1 | Top-5 |",
        "|---:|---:|---:|---:|",
    ]
    rows_printed = [
        f"| {p['repetitions']} | {p['groups']} | {p['top1']:.1%} | {p['top5']:.1%} |"
        for p in report["curve"]
    ]
    assert out[3:6] == rows_printed
    assert out[6] == f"wrote {run_dir / 'repetitions.json'}"


# A temporal-spatial convolution small enough for 3 channels x 4 time points.
SMALL_TSCONV = ContrastiveConfig(
    seed=0,
    validation_concepts=5,
    dropout=0.1,
    batch_size=16,
    epochs=12,
    learning_rate=0.01,
    weight_decay=0.001,
    encoder="tsconv",
    filters=8,
    temporal_kernel=2,
    pool=2,
    pool_stride=1,
)


def test_earlier_configs_record_the_same_settings() -> None:
    def recorded(name: str) -> dict[str, Any]:
        config = load_config(
            REPO_ROOT / "configs" / "contrastive" / name, ContrastiveConfig
        )
        return config.model_dump(mode="json", exclude_defaults=True)

    mlp = {
        "seed": 0,
        "validation_concepts": 200,
        "hidden": 1024,
        "dropout": 0.5,
        "batch_size": 256,
        "epochs": 50,
        "learning_rate": 0.0003,
        "weight_decay": 0.01,
    }
    assert recorded("mlp.yaml") == mlp
    assert recorded("mlp-shuffled.yaml") == mlp | {"shuffle_targets": True}
    tsconv = {k: v for k, v in mlp.items() if k != "hidden"} | {"encoder": "tsconv"}
    assert recorded("tsconv.yaml") == tsconv


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"hidden": None}, "needs hidden"),
        ({"pool": 3}, "settings of tsconv, not of mlp"),
        ({"encoder": "tsconv"}, "hidden is a setting of the mlp"),
    ],
)
def test_settings_must_fit_the_encoder(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ContrastiveConfig.model_validate(SMALL.model_dump() | settings)


def test_a_full_dump_of_either_encoder_loads_again() -> None:
    for config in (SMALL, SMALL_TSCONV):
        assert ContrastiveConfig.model_validate(config.model_dump()) == config


def test_the_config_chooses_the_encoder() -> None:
    mean, scale = torch.zeros(3, 4), torch.ones(3, 4)
    assert isinstance(build_encoder(SMALL, mean, scale, dim=8), MLPEncoder)
    convolution = build_encoder(SMALL_TSCONV, mean, scale, dim=8)
    assert isinstance(convolution, TSConvEncoder)
    assert convolution.features[0].weight.shape == (8, 1, 1, 2)


def test_weight_decay_covers_the_convolution_kernels() -> None:
    model = build_encoder(SMALL_TSCONV, torch.zeros(3, 4), torch.ones(3, 4), dim=8)
    decayed, spared = make_optimizer(
        model, ContrastiveLoss(), SMALL_TSCONV
    ).param_groups
    kernels = {id(m.weight) for m in model.modules() if isinstance(m, nn.Conv2d)}
    assert kernels <= {id(p) for p in decayed["params"]}
    norms = {
        id(p)
        for m in model.modules()
        if isinstance(m, nn.BatchNorm2d | nn.LayerNorm)
        for p in m.parameters()
    }
    assert norms <= {id(p) for p in spared["params"]}


def test_a_convolutional_run_learns_resumes_and_scores(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    config = SMALL_TSCONV.model_copy(update={"epochs": 4})
    straight = train_contrastive(
        split, vectors, config, run_dir=tmp_path / "a", device=CPU, log=lambda _: None
    )
    assert straight.best["top1"] >= 0.6, "the encoder should beat 20% chance"

    def stop_after_one() -> None:
        raise PreemptedError

    with pytest.raises(PreemptedError):
        train_contrastive(
            split,
            vectors,
            config,
            run_dir=tmp_path / "b",
            device=CPU,
            log=lambda _: None,
            after_checkpoint=stop_after_one,
        )
    resumed = train_contrastive(
        split, vectors, config, run_dir=tmp_path / "b", device=CPU, log=lambda _: None
    )
    assert without_times(resumed.history) == without_times(straight.history)
    b = torch.load(tmp_path / "b" / "last.pt", weights_only=True)["encoder"]
    assert any("running_mean" in name for name in b)
    for name, tensor in torch.load(tmp_path / "a" / "last.pt", weights_only=True)[
        "encoder"
    ].items():
        torch.testing.assert_close(b[name], tensor, rtol=0, atol=0)
    test_split, rows = held_out_partition(split, config)
    report = evaluate_run(tmp_path / "a", test_split, vectors[rows], config, device=CPU)
    assert report["config"]["encoder"] == "tsconv"
    assert report["checkpoint"]["epoch"] == straight.best["epoch"]
    with pytest.raises(ConfigError, match="other settings"):
        evaluate_run(tmp_path / "a", test_split, vectors[rows], SMALL, device=CPU)


# A Transformer small enough for 3 channels x 4 time points: two tokens.
SMALL_TRANSFORMER = ContrastiveConfig(
    seed=0,
    validation_concepts=5,
    dropout=0.1,
    batch_size=16,
    epochs=12,
    learning_rate=0.003,
    weight_decay=0.001,
    encoder="transformer",
    patch=2,
    width=8,
    depth=1,
    heads=2,
)


def test_the_shipped_transformer_config_records_its_settings() -> None:
    config = load_config(
        REPO_ROOT / "configs" / "contrastive" / "transformer.yaml", ContrastiveConfig
    )
    assert config.model_dump(mode="json", exclude_defaults=True) == {
        "seed": 0,
        "validation_concepts": 200,
        "dropout": 0.1,
        "batch_size": 256,
        "epochs": 50,
        "learning_rate": 0.0003,
        "weight_decay": 0.01,
        "encoder": "transformer",
    }


@pytest.mark.parametrize(
    ("base", "settings", "message"),
    [
        (SMALL, {"width": 64}, "settings of transformer, not of mlp"),
        (SMALL_TSCONV, {"depth": 2}, "settings of transformer, not of tsconv"),
        (SMALL_TRANSFORMER, {"pool": 3}, "settings of tsconv, not of transformer"),
        (SMALL_TRANSFORMER, {"hidden": 16}, "hidden is a setting of the mlp"),
    ],
)
def test_settings_belong_to_their_encoder(
    base: ContrastiveConfig, settings: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ContrastiveConfig.model_validate(base.model_dump() | settings)


def test_a_transformer_run_learns_resumes_and_scores(tmp_path: Path) -> None:
    split, vectors = learnable_split()
    config = SMALL_TRANSFORMER.model_copy(update={"epochs": 4})
    model = build_encoder(config, torch.zeros(3, 4), torch.ones(3, 4), dim=8)
    assert isinstance(model, TransformerEncoder)
    assert ContrastiveConfig.model_validate(config.model_dump()) == config
    straight = train_contrastive(
        split, vectors, config, run_dir=tmp_path / "a", device=CPU, log=lambda _: None
    )
    assert straight.best["top1"] >= 0.6, "the encoder should beat 20% chance"

    def stop_after_one() -> None:
        raise PreemptedError

    with pytest.raises(PreemptedError):
        train_contrastive(
            split,
            vectors,
            config,
            run_dir=tmp_path / "b",
            device=CPU,
            log=lambda _: None,
            after_checkpoint=stop_after_one,
        )
    resumed = train_contrastive(
        split, vectors, config, run_dir=tmp_path / "b", device=CPU, log=lambda _: None
    )
    assert without_times(resumed.history) == without_times(straight.history)
    test_split, rows = held_out_partition(split, config)
    report = evaluate_run(tmp_path / "a", test_split, vectors[rows], config, device=CPU)
    assert report["config"]["encoder"] == "transformer"
    assert report["checkpoint"]["epoch"] == straight.best["epoch"]
