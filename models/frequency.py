"""Frequency-band energy summary for FBES-MAE (Supplement S1.1)."""

import math

import torch
from torch.nn import functional as F


def _filter_bank(device):
    axis = torch.fft.fftfreq(320, device=device, dtype=torch.float32)
    fx, fy = torch.meshgrid(axis, axis, indexing="xy")
    radius = torch.sqrt(fx.square() + fy.square())
    angle = torch.atan2(fy, fx)
    filters, centers = [], []
    for scale in range(4):
        frequency = math.sqrt(2) * 2**scale / 32
        distance = torch.log(radius.clamp_min(1e-12) / frequency) / (0.5 * math.log(2))
        radial = torch.exp(-0.5 * distance.square())
        for orientation in range(4):
            theta = orientation * math.pi / 4
            angular = torch.exp(3 * (torch.cos(angle - theta) - 1))
            filters.append(radial * angular)
            centers.append((frequency * math.cos(theta), frequency * math.sin(theta)))
    bank = torch.stack(filters)
    bank[:, 0, 0] = 0
    bank = bank / bank.amax(dim=(-2, -1), keepdim=True)
    return bank.to(torch.complex64), torch.tensor(centers, device=device, dtype=torch.float32)


def band_energy(rgb):
    """Filter the entire patch before any positions are selected. Shape: (B, 16, 64)."""
    bank, centers = _filter_bank(rgb.device)
    luminance = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
    centered = luminance - luminance.mean((-2, -1), keepdim=True)
    padded = F.pad(centered, (32,) * 4, mode="reflect")
    filtered = torch.fft.ifft2(torch.fft.fft2(padded) * bank[None])
    cropped = filtered[..., 32:-32, 32:-32]
    blocks = cropped.reshape(-1, 16, 8, 32, 8, 32).permute(0, 1, 2, 4, 3, 5)

    # Demodulate about the block center and pool with a unit-sum Hann window.
    window = torch.hann_window(32, periodic=False, device=rgb.device, dtype=rgb.dtype)
    weights = window[:, None] * window[None, :]
    weights = weights / weights.sum()
    offset = torch.arange(32, device=rgb.device, dtype=rgb.dtype) - 15.5
    phase = centers[:, 0, None, None] * offset[None, None, :]
    phase = phase + centers[:, 1, None, None] * offset[None, :, None]
    kernel = weights * torch.exp(-2j * math.pi * phase)
    coefficients = (blocks * kernel[None, :, None, None]).sum(dim=(-1, -2))
    return coefficients.abs().square().flatten(2)


def frequency_summary(energy, visible):
    """Pool only visible positions, then append zero to the 16 log energy shares."""
    means = (energy * visible[:, None, :]).sum(-1) / visible.sum(-1, keepdim=True)
    total = means.sum(-1, keepdim=True).clamp_min(1e-8)
    log_shares = (means / total).clamp_min(1e-8).log()
    return torch.cat((log_shares, torch.zeros_like(total)), dim=-1)
