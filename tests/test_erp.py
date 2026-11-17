"""Tests for the evoked response and reliability summaries on synthetic EEG."""

import numpy as np
import pytest

from eegdec.analysis.erp import evoked_response, peak_latency, split_half_reliability

TIMES = -0.2 + np.arange(100) / 100


def test_evoked_mean_and_standard_error_are_across_images() -> None:
    # Image i has the constant value i in every repetition, channel and time.
    eeg = np.broadcast_to(np.arange(5.0)[:, None, None, None], (5, 4, 2, 3))
    evoked = evoked_response(eeg)
    np.testing.assert_allclose(evoked.mean, np.full((2, 3), 2.0))
    expected_sem = np.std(np.arange(5.0), ddof=1) / np.sqrt(5)
    np.testing.assert_allclose(evoked.sem, np.full((2, 3), expected_sem))


def test_repetition_noise_does_not_enter_the_standard_error() -> None:
    # Every image has the same mean; only repetitions differ.
    eeg = np.zeros((3, 4, 1, 1))
    eeg[:, :2] = 1.0
    eeg[:, 2:] = -1.0
    np.testing.assert_allclose(evoked_response(eeg).sem, [[0.0]])


def test_evoked_response_needs_two_images() -> None:
    with pytest.raises(ValueError, match="at least 2 images"):
        evoked_response(np.zeros((1, 4, 2, 3)))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_peak_latency_finds_the_largest_deflection(sign: float) -> None:
    signal = sign * np.exp(-(((TIMES - 0.1) / 0.02) ** 2))
    assert peak_latency(TIMES, signal, (0.05, 0.25)) == pytest.approx(0.1)


def test_peak_latency_only_looks_inside_the_window() -> None:
    signal = np.exp(-(((TIMES - 0.1) / 0.02) ** 2)) + 0.5 * np.exp(
        -(((TIMES - 0.3) / 0.02) ** 2)
    )
    assert peak_latency(TIMES, signal, (0.2, 0.5)) == pytest.approx(0.3)


def test_peak_latency_rejects_an_empty_window() -> None:
    with pytest.raises(ValueError, match="no time points inside"):
        peak_latency(TIMES, np.zeros(100), (1.0, 2.0))


def synthetic_eeg(
    signal_std: float, noise_std: float, seed: int = 0
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
    """400 images x 20 repetitions: a fixed image response plus fresh noise."""
    rng = np.random.default_rng(seed)
    image_response = signal_std * rng.standard_normal((400, 1, 2, 5))
    noise = noise_std * rng.standard_normal((400, 20, 2, 5))
    result: np.ndarray[tuple[int, ...], np.dtype[np.float64]] = image_response + noise
    return result


def test_reliability_follows_the_averaging_theory() -> None:
    # Averaging k repetitions keeps the image variance s^2 and divides the
    # noise variance n^2 by k, so the expected correlation is s^2 / (s^2 + n^2/k).
    k = np.array([1, 2, 5, 10])
    reliability = split_half_reliability(synthetic_eeg(1.0, 2.0), list(k), seed=0)
    np.testing.assert_allclose(reliability, 1 / (1 + 4 / k), atol=0.04)
    assert np.all(np.diff(reliability) > 0)


def test_pure_noise_has_no_reliability() -> None:
    reliability = split_half_reliability(synthetic_eeg(0.0, 1.0), [1, 5, 10], seed=0)
    np.testing.assert_allclose(reliability, 0.0, atol=0.03)


def test_a_response_shared_by_all_images_is_not_image_specific() -> None:
    # A large evoked response common to every image, plus noise: the responses
    # agree across halves, but nothing distinguishes one image from another.
    shared = 3.0 * np.sin(np.arange(10.0)).reshape(1, 1, 2, 5)
    eeg = shared + synthetic_eeg(0.0, 1.0)
    reliability = split_half_reliability(eeg, [1, 5, 10], seed=0)
    np.testing.assert_allclose(reliability, 0.0, atol=0.03)


def test_reliability_is_reproducible_from_the_seed() -> None:
    eeg = synthetic_eeg(1.0, 2.0)
    first = split_half_reliability(eeg, [1, 3], seed=7)
    np.random.seed(123)  # global random state must not matter
    np.testing.assert_array_equal(first, split_half_reliability(eeg, [1, 3], seed=7))
    assert not np.array_equal(first, split_half_reliability(eeg, [1, 3], seed=8))


@pytest.mark.parametrize("k", [0, 11])
def test_halves_must_fit_in_the_repetitions(k: int) -> None:
    with pytest.raises(ValueError, match="two disjoint halves of 20 repetitions"):
        split_half_reliability(synthetic_eeg(1.0, 1.0), [1, k], seed=0)


def test_constant_data_is_rejected() -> None:
    with pytest.raises(ValueError, match="constant across images"):
        split_half_reliability(np.ones((10, 4, 1, 1)), [1, 2], seed=0)
