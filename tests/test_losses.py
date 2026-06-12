from __future__ import annotations

import torch

from chem_jepa.models.losses import jepa_loss, latent_mse_loss, multi_view_mse_loss, sigreg_loss


def test_latent_mse_loss_zero_for_equal_latents() -> None:
    z = torch.randn(4, 8)

    loss = latent_mse_loss(z, z)

    assert loss.item() == 0.0


def test_multi_view_mse_loss_averages_pairs() -> None:
    latents = {
        "a": torch.zeros(2, 3),
        "b": torch.ones(2, 3),
        "c": torch.ones(2, 3) * 2.0,
    }

    loss = multi_view_mse_loss(latents)

    assert torch.isclose(loss, torch.tensor(2.0))


def test_sigreg_loss_is_scalar() -> None:
    z = torch.randn(16, 8)

    loss = sigreg_loss(z)

    assert loss.ndim == 0
    assert loss.item() >= 0.0


def test_jepa_loss_combines_terms() -> None:
    latents = {
        "obs": torch.randn(4, 8),
        "desc": torch.randn(4, 8),
    }
    prediction = torch.randn(4, 8)
    target = torch.randn(4, 8)

    loss = jepa_loss(latents, prediction=prediction, prediction_target=target, sigreg_weight=0.1)

    assert loss.total.ndim == 0
    assert loss.alignment.ndim == 0
    assert loss.prediction.ndim == 0
    assert loss.sigreg.ndim == 0
