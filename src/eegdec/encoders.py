"""EEG encoders beyond the MLP, for the contrastive decoder.

Every encoder takes EEG trials (trials x channels x times), standardizes each
channel and time point with statistics stored as buffers, and returns unit
vectors in CLIP's image space, so `eegdec.contrastive` trains, saves and
scores them all the same way.
"""

import torch.nn.functional as F  # noqa: N812 - the usual PyTorch alias
from torch import Tensor, nn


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
