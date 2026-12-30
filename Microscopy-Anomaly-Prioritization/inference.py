"""Extract patch-level readouts using the four fixed FBES-MAE passes."""

import torch

from models.masking import visible_masks


@torch.inference_mode()
def patch_readouts(model, rgb):
    """Return four vectors of length B for any RGB batch with model.eval() set."""
    if model.training:
        raise ValueError("Call model.eval() before extracting readouts")
    blocks, energy = model.prepare(rgb)
    passes = []
    for visible in visible_masks(rgb.device):
        mean, raw_log_variance, target = model.predict_masked(
            blocks, energy, visible.expand(len(rgb), -1)
        )
        log_variance = raw_log_variance.clamp(-12, 6)
        variance = log_variance.exp()
        error = (target - mean).square()
        terms = (error, variance, log_variance, error / variance)
        passes.append(torch.stack([term.mean(-1).mean(-1) for term in terms], dim=1))
    averages = torch.stack(passes).double().mean(0)
    names = ("E", "V", "mean_log_variance", "mean_elementwise_ratio")
    return dict(zip(names, averages.unbind(1)))
