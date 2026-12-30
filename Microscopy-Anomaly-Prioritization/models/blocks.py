"""Block embedding and cross-attention for masked RGB prediction."""

from torch import nn


class BlockEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.GELU(),
            nn.Conv2d(32, 32, 3), nn.GELU(),
            nn.Conv2d(32, 64, 3), nn.GELU(),
        )

    def forward(self, blocks):
        # Three 3 by 3 convolutions need only this 7 by 7 receptive field
        # to compute the output at zero-based location (16, 16) of each block.
        batch, count = blocks.shape[:2]
        centers = blocks[..., 13:20, 13:20].reshape(-1, 3, 7, 7)
        return self.layers(centers).reshape(batch, count, 64)


class PositionEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        # The 8 by 8 grid uses entries 2 through 9 of each position table.
        self.row = nn.Embedding(12, 64)
        self.column = nn.Embedding(12, 64)
        # The RGB branch uses index 0 in both identity tables for every block.
        self.channel = nn.Embedding(1, 64)
        self.branch = nn.Embedding(3, 64)

    def forward(self, indices):
        rows = self.row(indices // 8 + 2)
        columns = self.column(indices % 8 + 2)
        return rows + columns + self.branch.weight[0]


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = nn.MultiheadAttention(64, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(64)
        self.norm2 = nn.LayerNorm(64)
        self.ffn = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 64))
        self.out = nn.Linear(64, 2 * 3 * 32 * 32)

    def forward(self, queries, encoded):
        attended, _ = self.cross(queries, encoded, encoded, need_weights=False)
        hidden = self.norm1(queries + attended)
        hidden = self.norm2(hidden + self.ffn(hidden))
        return self.out(hidden).chunk(2, dim=-1)
