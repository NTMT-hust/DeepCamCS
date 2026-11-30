"""Attributions: the readout map (the guidance mask) and Integrated Gradients (the gene export).

* ``readout_cam``              each gene's exact contribution to the target logit, placed at its pixel
* ``integrated_gradients``     IG of the target logit, zero baseline, batched over the interpolation path
                               (eval mode: the same result as one image at a time)
* ``gene_level_attributions``  read an attribution map at every gene's pixel
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def readout_cam(model: nn.Module, x: torch.Tensor, pixels: list, targets: torch.Tensor | None = None) -> tuple:
    """Gene-level class activation map of the gene-readout head.

    Each gene's exact contribution to the target logit (``GeneReadoutClassifier.gene_contributions``), placed at
    the gene's pixel; 0 on empty pixels. ``pixels``: per omics (rows, cols) as long tensors on x's device, genes
    in the model's order. Returns ``(cam [B, C, H, W], logits)``; targets default to the predicted classes."""
    model.eval()
    with torch.no_grad():
        contrib, logits = model.gene_contributions(x)
        tg = logits.argmax(1) if targets is None else targets
        c = contrib.gather(1, tg.view(-1, 1, 1).expand(-1, 1, contrib.size(2))).squeeze(1)       # [B, G]
        cam = torch.zeros_like(x)
        start = 0
        for o, (rows, cols) in enumerate(pixels):
            cam[:, o, rows, cols] = c[:, start:start + len(rows)].to(cam.dtype)
            start += len(rows)
    return cam, logits


def integrated_gradients(model: nn.Module, x: torch.Tensor, targets: torch.Tensor, steps: int = 64,
                         max_batch: int = 72) -> torch.Tensor:
    """IG of the target logit: ``x * sum_s grad logit(alpha_s * x) / (steps + 1)`` with alpha_s = s / steps,
    s = 0..steps (zero baseline)."""
    model.eval()
    alphas = np.arange(steps + 1) / steps
    B, S = x.size(0), len(alphas)
    a = torch.as_tensor(np.asarray(alphas), dtype=x.dtype, device=x.device)
    total = torch.zeros_like(x)

    def grads(xs: torch.Tensor, tg: torch.Tensor) -> torch.Tensor:
        xs = xs.detach().requires_grad_(True)
        out = model(xs)
        return torch.autograd.grad(out.gather(1, tg.unsqueeze(1)).sum(), xs)[0]

    if S <= max_batch:                      # several samples per pass, all steps of a sample together
        per_pass = max(1, max_batch // S)
        for s0 in range(0, B, per_pass):
            xb = x[s0:s0 + per_pass]
            k = xb.size(0)
            xs = (a.view(1, S, 1, 1, 1) * xb.unsqueeze(1)).reshape(k * S, *x.shape[1:])
            total[s0:s0 + k] = grads(xs, targets[s0:s0 + k].repeat_interleave(S)).view(k, S, *x.shape[1:]).sum(1)
    else:                                   # one sample at a time, steps in chunks
        for b in range(B):
            for t0 in range(0, S, max_batch):
                at = a[t0:t0 + max_batch]
                total[b] += grads(at.view(-1, 1, 1, 1) * x[b].unsqueeze(0), targets[b].repeat(len(at))).sum(0)
    return x.detach() * total / (steps + 1)


def gene_level_attributions(attr: np.ndarray, pixel_index: list) -> list:
    """``attr`` [N, C, H, W] -> per omics [N, n_features] float32 (the value at each feature's pixel)."""
    return [attr[:, c, rows, cols].astype(np.float32) for c, (rows, cols) in enumerate(pixel_index)]
