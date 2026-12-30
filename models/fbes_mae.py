"""FBES-MAE for 256 by 256 RGB patches (Sections 2.2 and 2.3)."""

import torch
from torch import nn

from .blocks import BlockEmbedding, Decoder, PositionEmbedding
from .frequency import band_energy, frequency_summary


class FBESMAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = BlockEmbedding()
        self.position = PositionEmbedding()
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=256, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.decoder = Decoder()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 64))
        self.summary_projection = nn.Linear(17, 64)

    def prepare(self, rgb):
        """Compute blocks and full-patch energies once for one or more visible sets."""
        if rgb.ndim != 4 or rgb.shape[1:] != (3, 256, 256) or not len(rgb):
            raise ValueError("Expected a nonempty (B, 3, 256, 256) RGB batch")
        if rgb.dtype != torch.float32 or not ((rgb >= 0) & (rgb <= 1)).all():
            raise ValueError("Use float32 RGB values in [0, 1]")
        blocks = rgb.reshape(-1, 3, 8, 32, 8, 32).permute(0, 2, 4, 1, 3, 5)
        return blocks.reshape(-1, 64, 3, 32, 32), band_energy(rgb)

    def predict_masked(self, blocks, energy, visible):
        """Predict the 48 nonvisible blocks per patch in row-major order."""
        batch = len(blocks)
        if visible.shape != (batch, 64) or visible.dtype != torch.bool:
            raise ValueError("Expected a (B, 64) boolean visibility mask")
        if visible.device != blocks.device or not (visible.sum(1) == 16).all():
            raise ValueError("Select 16 visible positions per patch on the input device")
        rows = torch.arange(batch, device=blocks.device)[:, None]
        source = visible.nonzero(as_tuple=True)[1].reshape(batch, 16)
        target = (~visible).nonzero(as_tuple=True)[1].reshape(batch, 48)
        tokens = self.embedding(blocks[rows, source])
        channel = self.position.channel.weight[0]
        encoded = self.encoder(tokens + channel + self.position(source))
        summary = frequency_summary(energy, visible)
        queries = self.mask_token + self.position(target) + channel
        queries = queries + self.summary_projection(summary)[:, None, :]
        mean, log_variance = self.decoder(queries, encoded)
        return mean, log_variance, blocks[rows, target].flatten(2)

    def forward(self, rgb, visible):
        """Return predicted mean, raw log variance and target, each (B, 48, 3072)."""
        return self.predict_masked(*self.prepare(rgb), visible)


def gaussian_nll(mean, log_variance, target):
    """Mean Gaussian negative log-likelihood without the additive constant (Eq. 7)."""
    clipped = log_variance.clamp(-12, 6)
    squared_error = (target - mean).square()
    return 0.5 * (squared_error * torch.exp(-clipped) + clipped).mean()
