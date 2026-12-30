"""Visible positions on the row-major 8 by 8 block grid (Supplement S1.2)."""

import torch

# Each digit gives the one pass in which the block is visible.
_VISIBLE_PASS = (
    "32244212"
    "23123343"
    "14212133"
    "13133214"
    "12431243"
    "14324421"
    "41233442"
    "24143114"
)


def visible_masks(device=None):
    """Return four boolean rows of length 64. True means visible, not masked."""
    grid = torch.tensor(list(map(int, _VISIBLE_PASS)), device=device)
    return grid[None, :] == torch.arange(1, 5, device=device)[:, None]
