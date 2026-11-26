"""Tests for the contrastive EEG encoder, its loss and retrieval scoring."""

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - the usual PyTorch alias
from torch import Tensor, nn

from eegdec.contrastive import (
    MAX_LOGIT_SCALE,
    ContrastiveLoss,
    MLPEncoder,
    hold_out_concepts,
    input_statistics,
    top_k_accuracy,
    trial_batches,
    validation_accuracy,
)

CPU = torch.device("cpu")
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
