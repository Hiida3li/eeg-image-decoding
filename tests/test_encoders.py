"""Tests for the EEG encoders beyond the MLP."""

import pytest
import torch

from eegdec.encoders import TransformerEncoder, TSConvEncoder, tsconv_length

SETTINGS = {"filters": 6, "temporal_kernel": 3, "pool": 4, "pool_stride": 2}


def tsconv(channels: int = 5, times: int = 20, **kwargs: float) -> TSConvEncoder:
    torch.manual_seed(0)
    mean = torch.randn(channels, times)
    scale = torch.rand(channels, times) + 0.5
    settings = SETTINGS | kwargs
    return TSConvEncoder(
        mean,
        scale,
        dim=8,
        dropout=0.0,
        filters=int(settings["filters"]),
        temporal_kernel=int(settings["temporal_kernel"]),
        pool=int(settings["pool"]),
        pool_stride=int(settings["pool_stride"]),
    )


def test_the_rescaled_kernels_keep_nices_feature_count() -> None:
    # NICE: 250 samples at 250 Hz, kernel 25, pooling over 51 every 5.
    nice = tsconv_length(250, temporal_kernel=25, pool=51, pool_stride=5)
    here = tsconv_length(100, temporal_kernel=10, pool=20, pool_stride=2)
    assert nice == here == 36


def test_too_few_time_points_are_rejected() -> None:
    with pytest.raises(ValueError, match="too few"):
        tsconv_length(10, temporal_kernel=5, pool=7, pool_stride=1)
    with pytest.raises(ValueError, match="too few"):
        tsconv(times=5)


def test_the_encoder_gives_unit_vectors() -> None:
    model = tsconv().eval()
    vectors = model(torch.randn(7, 5, 20))
    assert vectors.shape == (7, 8)
    torch.testing.assert_close(vectors.norm(dim=1), torch.ones(7))
    assert not torch.allclose(vectors[0], vectors[1])


def test_the_spatial_filter_spans_every_channel() -> None:
    model = tsconv(channels=5)
    spatial = model.features[4]
    assert isinstance(spatial, torch.nn.Conv2d)
    assert spatial.weight.shape == (6, 6, 5, 1)
    assert model.project.in_features == 6 * tsconv_length(
        20, temporal_kernel=3, pool=4, pool_stride=2
    )


def test_the_standardization_is_saved_and_applied() -> None:
    first = tsconv().eval()
    state = first.state_dict()
    assert {"mean", "scale"} <= set(state)
    second = TSConvEncoder(
        torch.zeros(5, 20), torch.ones(5, 20), dim=8, dropout=0.0, **SETTINGS
    )
    second.load_state_dict(state)
    second.eval()
    eeg = torch.randn(3, 5, 20)
    torch.testing.assert_close(second(eeg), first(eeg), rtol=0, atol=0)
    # Standardizing by hand and feeding a neutral encoder gives the same vectors.
    neutral = tsconv().eval()
    neutral.mean.zero_()
    neutral.scale.fill_(1.0)
    standardized = (eeg - first.mean) / first.scale
    torch.testing.assert_close(neutral(standardized), first(eeg))


def test_the_encoder_rejects_mismatched_statistics() -> None:
    with pytest.raises(ValueError, match="channels x times"):
        TSConvEncoder(
            torch.zeros(5, 20), torch.ones(5, 21), dim=8, dropout=0.0, **SETTINGS
        )


def transformer(
    channels: int = 5, times: int = 20, **kwargs: int
) -> TransformerEncoder:
    torch.manual_seed(0)
    settings = {"patch": 4, "width": 8, "depth": 2, "heads": 2} | kwargs
    return TransformerEncoder(
        torch.randn(channels, times),
        torch.rand(channels, times) + 0.5,
        dim=8,
        dropout=0.0,
        **settings,
    )


def test_the_transformer_gives_unit_vectors() -> None:
    model = transformer().eval()
    vectors = model(torch.randn(7, 5, 20))
    assert vectors.shape == (7, 8)
    torch.testing.assert_close(vectors.norm(dim=1), torch.ones(7))
    assert model.n_tokens == 5


def test_each_patch_holds_one_time_window_of_every_channel() -> None:
    model = transformer()
    eeg = torch.randn(2, 5, 20)
    patches = model.patches(eeg)
    assert patches.shape == (2, 5, 20)
    standardized = (eeg - model.mean) / model.scale
    torch.testing.assert_close(patches[:, 2].reshape(2, 5, 4), standardized[:, :, 8:12])


def test_every_patch_reaches_the_output() -> None:
    model = transformer().eval()
    eeg = torch.randn(1, 5, 20)
    for window in (slice(0, 4), slice(16, 20)):
        changed = eeg.clone()
        changed[:, :, window] += 1.0
        assert not torch.allclose(model(changed), model(eeg))


def test_the_order_of_the_patches_matters() -> None:
    # Without positions, attention and the mean over tokens ignore the order.
    model = transformer().eval()
    model.mean.zero_()
    model.scale.fill_(1.0)
    eeg = torch.randn(1, 5, 20)
    swapped = torch.cat([eeg[:, :, 4:8], eeg[:, :, 0:4], eeg[:, :, 8:]], dim=2)
    assert not torch.allclose(model(swapped), model(eeg))


def test_trials_do_not_attend_to_each_other() -> None:
    model = transformer().eval()
    eeg = torch.randn(4, 5, 20)
    torch.testing.assert_close(model(eeg)[:1], model(eeg[:1]))


def test_the_transformer_rejects_shapes_it_cannot_split() -> None:
    with pytest.raises(ValueError, match="patches of 3"):
        transformer(patch=3)
    with pytest.raises(ValueError, match="3 heads"):
        transformer(heads=3)
