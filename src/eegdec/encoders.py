"""EEG encoders beyond the MLP, for the contrastive decoder.

Every encoder takes EEG trials (trials x channels x times), standardizes each
channel and time point with statistics stored as buffers, and returns unit
vectors in CLIP's image space, so `eegdec.contrastive` trains, saves and
scores them all the same way.
"""

from collections.abc import Mapping

import torch
import torch.nn.functional as F  # noqa: N812 - the usual PyTorch alias
from torch import Tensor, nn

# The parts of a TransformerEncoder that each contrastive run sets itself.
NOT_IN_TRUNK = frozenset({"mean", "scale", "head"})


def tsconv_length(
    times: int, *, temporal_kernel: int, pool: int, pool_stride: int
) -> int:
    """Time points left after the temporal convolution and the pooling."""
    convolved = times - temporal_kernel + 1
    if convolved < pool:
        raise ValueError(
            f"{times} time points are too few for a temporal kernel of "
            f"{temporal_kernel} followed by pooling over {pool}"
        )
    return (convolved - pool) // pool_stride + 1


class TSConvEncoder(nn.Module):
    """NICE's temporal-spatial convolution (Song et al., 2024), sized by settings.

    A temporal convolution learns `filters` filters along time, average
    pooling smooths and shortens them, and a spatial convolution mixes all
    channels at once; batch normalization and ELU follow each convolution.
    A 1 x 1 convolution and a flatten give the features, which a linear layer
    projects to `dim`, followed by a residual GELU block and layer
    normalization, as in NICE's projection head. The output has unit length.

    NICE's kernels are given in samples at 250 Hz; the defaults of
    `ContrastiveConfig` rescale them to the 100 Hz data used here.
    """

    mean: Tensor
    scale: Tensor

    def __init__(
        self,
        mean: Tensor,
        scale: Tensor,
        *,
        dim: int,
        dropout: float,
        filters: int,
        temporal_kernel: int,
        pool: int,
        pool_stride: int,
    ) -> None:
        """Layers for EEG shaped like `mean` (channels x times)."""
        super().__init__()
        if mean.shape != scale.shape or mean.ndim != 2:
            raise ValueError(
                f"mean {tuple(mean.shape)} and scale {tuple(scale.shape)} must "
                "both be channels x times"
            )
        channels, times = mean.shape
        length = tsconv_length(
            times, temporal_kernel=temporal_kernel, pool=pool, pool_stride=pool_stride
        )
        self.register_buffer("mean", mean.detach().clone().float())
        self.register_buffer("scale", scale.detach().clone().float())
        self.features = nn.Sequential(
            nn.Conv2d(1, filters, (1, temporal_kernel)),
            nn.AvgPool2d((1, pool), (1, pool_stride)),
            nn.BatchNorm2d(filters),
            nn.ELU(),
            nn.Conv2d(filters, filters, (channels, 1)),
            nn.BatchNorm2d(filters),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Conv2d(filters, filters, (1, 1)),
            nn.Flatten(),
        )
        self.project = nn.Linear(filters * length, dim)
        self.residual = nn.Sequential(
            nn.GELU(), nn.Linear(dim, dim), nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, eeg: Tensor) -> Tensor:
        """Unit vectors (trials x dim) for EEG trials (trials x channels x times)."""
        standardized = ((eeg - self.mean) / self.scale).unsqueeze(1)
        projected = self.project(self.features(standardized))
        features: Tensor = self.norm(projected + self.residual(projected))
        return F.normalize(features, dim=-1)


class TransformerEncoder(nn.Module):
    """Self-attention over time patches of the EEG.

    The standardized trial is cut into `times // patch` patches of `patch`
    time points, each spanning all channels. A linear layer embeds each patch
    as a token of `width` values, a learned position is added, and `depth`
    pre-norm Transformer layers with `heads` attention heads relate the
    tokens. The mean of the final tokens is projected to `dim` and scaled to
    unit length.

    `patches` and `encode` are exposed separately so that self-supervised
    pretraining can hide some tokens between them, and `trunk` and
    `load_trunk` carry the pretrained weights over to a contrastive run.
    """

    mean: Tensor
    scale: Tensor

    def __init__(
        self,
        mean: Tensor,
        scale: Tensor,
        *,
        dim: int,
        dropout: float,
        patch: int,
        width: int,
        depth: int,
        heads: int,
    ) -> None:
        """Layers for EEG shaped like `mean` (channels x times)."""
        super().__init__()
        if mean.shape != scale.shape or mean.ndim != 2:
            raise ValueError(
                f"mean {tuple(mean.shape)} and scale {tuple(scale.shape)} must "
                "both be channels x times"
            )
        channels, times = mean.shape
        if times % patch:
            raise ValueError(
                f"{times} time points do not split into patches of {patch}"
            )
        if width % heads:
            raise ValueError(f"a width of {width} does not split into {heads} heads")
        self.patch = patch
        self.n_tokens = times // patch
        self.register_buffer("mean", mean.detach().clone().float())
        self.register_buffer("scale", scale.detach().clone().float())
        self.embed = nn.Linear(channels * patch, width)
        self.position = nn.Parameter(torch.randn(self.n_tokens, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            dim_feedforward=4 * width,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, dim)

    def patches(self, eeg: Tensor) -> Tensor:
        """Standardized trials as patches: trials x tokens x (channels * patch)."""
        standardized = (eeg - self.mean) / self.scale
        trials, channels, _ = standardized.shape
        split = standardized.reshape(trials, channels, self.n_tokens, self.patch)
        return split.permute(0, 2, 1, 3).reshape(trials, self.n_tokens, -1)

    def encode(self, tokens: Tensor) -> Tensor:
        """Final token states (trials x tokens x width) from embedded tokens."""
        states: Tensor = self.norm(self.blocks(tokens + self.position))
        return states

    def forward(self, eeg: Tensor) -> Tensor:
        """Unit vectors (trials x dim) for EEG trials (trials x channels x times)."""
        states = self.encode(self.embed(self.patches(eeg)))
        return F.normalize(self.head(states.mean(dim=1)), dim=-1)

    def trunk(self) -> dict[str, Tensor]:
        """The weights pretraining learns: all but the standardization and head.

        A contrastive run computes its own standardization from its own
        fitting trials, and its head maps into the image space, which
        pretraining never sees.
        """
        return {
            name: tensor
            for name, tensor in self.state_dict().items()
            if name.split(".")[0] not in NOT_IN_TRUNK
        }

    def load_trunk(self, weights: Mapping[str, Tensor]) -> None:
        """Start from pretrained trunk weights; the standardization and head stay."""
        expected = set(self.trunk())
        if set(weights) != expected:
            raise ValueError(
                f"the trunk lacks {sorted(expected - set(weights))} and has "
                f"{sorted(set(weights) - expected)} besides"
            )
        self.load_state_dict(weights, strict=False)
