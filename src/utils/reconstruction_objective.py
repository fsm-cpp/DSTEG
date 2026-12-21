"""Reconstruction objectives shared by training, routing, and event building."""

from __future__ import annotations

import torch


RECONSTRUCTION_OBJECTIVE_VERSION = "mask_aware_v1"


def _is_flywheel(model_comment) -> bool:
    return str(model_comment).upper() == "FLYWHEEL"


def per_expert_reconstruction_error(reconstructions, target, model_comment):
    """Return one reconstruction score per sample and expert.

    FLYWHEEL scores use only observed physical channels.  The denominator is
    the number of observed physical cells for each sample, so a completely
    empty sample is a finite zero rather than NaN/Inf.  Existing CWRU/PU
    behavior remains the unmasked mean absolute error.
    """

    target = target.to(dtype=reconstructions.dtype)
    if not _is_flywheel(model_comment):
        return torch.abs(reconstructions - target.unsqueeze(1)).mean(dim=(2, 3))

    physical_target = target[..., :4]
    mask = target[..., 4:8].to(dtype=reconstructions.dtype).clamp(0.0, 1.0)
    physical_reconstructions = reconstructions[..., :4]
    absolute_error = torch.abs(physical_reconstructions - physical_target.unsqueeze(1))
    weighted_error = absolute_error * mask.unsqueeze(1)
    denominator = mask.sum(dim=(1, 2)).clamp_min(1.0).unsqueeze(1)
    return weighted_error.sum(dim=(2, 3)) / denominator


def best_expert_residual(reconstructions, target, best_indices, model_comment):
    """Return residuals for the selected expert with FLYWHEEL masking."""

    rows = torch.arange(reconstructions.shape[0], device=reconstructions.device)
    best = reconstructions[rows, best_indices.to(device=reconstructions.device, dtype=torch.long)]
    residual = target.to(dtype=best.dtype) - best
    if not _is_flywheel(model_comment):
        return residual

    mask = target[..., 4:8].to(dtype=residual.dtype).clamp(0.0, 1.0)
    output = torch.zeros_like(residual)
    output[..., :4] = residual[..., :4] * mask
    return output

