"""Losses for CHEM-JEPA prototypes."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class JEPALoss:
    """Container for a combined JEPA-style training loss."""

    total: torch.Tensor
    alignment: torch.Tensor
    prediction: torch.Tensor
    sigreg: torch.Tensor


def latent_mse_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean squared error between two latent batches."""

    if a.shape != b.shape:
        raise ValueError(f"Latent tensors must have matching shapes, got {a.shape=} and {b.shape=}")
    return F.mse_loss(a, b)


def multi_view_mse_loss(latents: dict[str, torch.Tensor]) -> torch.Tensor:
    """Average MSE over all pairs in a dictionary of matching reaction-view latents."""

    values = list(latents.values())
    if len(values) < 2:
        if not values:
            raise ValueError("At least one latent tensor is required")
        return values[0].new_zeros(())

    losses = []
    for idx, left in enumerate(values):
        for right in values[idx + 1 :]:
            losses.append(latent_mse_loss(left, right))
    return torch.stack(losses).mean()


def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    if n_rows != n_cols:
        raise ValueError(f"Expected a square matrix, got {x.shape=}")
    return x.flatten()[:-1].view(n_rows - 1, n_cols + 1)[:, 1:].flatten()


def sigreg_loss(
    z: torch.Tensor,
    *,
    eps: float = 1e-4,
    mean_weight: float = 1.0,
    std_weight: float = 1.0,
    cov_weight: float = 1.0,
) -> torch.Tensor:
    """Regularize latents toward an isotropic Gaussian batch distribution.

    This compact surrogate encourages zero mean, unit per-dimension standard
    deviation, and decorrelated dimensions. It is intentionally lightweight so it
    can be applied to every modality branch in early experiments.
    """

    if z.dim() != 2:
        raise ValueError(f"Expected latent tensor [B, D], got {z.shape=}")

    mean_loss = z.mean(dim=0).pow(2).mean()
    if z.shape[0] < 2:
        return mean_weight * mean_loss

    centered = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(centered.var(dim=0, unbiased=False) + eps)
    std_loss = (std - 1.0).pow(2).mean()

    cov = centered.T @ centered / (z.shape[0] - 1)
    cov_loss = _off_diagonal(cov).pow(2).mean()
    return mean_weight * mean_loss + std_weight * std_loss + cov_weight * cov_loss


def sigreg_multi_view_loss(latents: dict[str, torch.Tensor]) -> torch.Tensor:
    """Average SIGReg over all provided modality latents."""

    if not latents:
        raise ValueError("At least one latent tensor is required")
    return torch.stack([sigreg_loss(z) for z in latents.values()]).mean()


def jepa_loss(
    latents: dict[str, torch.Tensor],
    *,
    prediction: torch.Tensor | None = None,
    prediction_target: torch.Tensor | None = None,
    alignment_weight: float = 1.0,
    prediction_weight: float = 1.0,
    sigreg_weight: float = 1.0,
) -> JEPALoss:
    """Combine multi-view alignment, optional prediction MSE, and SIGReg."""

    alignment = multi_view_mse_loss(latents)
    if prediction is None and prediction_target is None:
        prediction_loss = alignment.new_zeros(())
    elif prediction is None or prediction_target is None:
        raise ValueError("prediction and prediction_target must be provided together")
    else:
        prediction_loss = latent_mse_loss(prediction, prediction_target)

    sigreg = sigreg_multi_view_loss(latents)
    total = alignment_weight * alignment + prediction_weight * prediction_loss + sigreg_weight * sigreg
    return JEPALoss(total=total, alignment=alignment, prediction=prediction_loss, sigreg=sigreg)
