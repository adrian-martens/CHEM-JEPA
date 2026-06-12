from __future__ import annotations

import pytest
import torch

from chem_jepa.models import DescriptorEncoder, ObservationBiDimEncoder, ReactionMatrixEncoder, ndp_cells


def test_ndp_cells_shape() -> None:
    x = torch.randn(2, 8, 3)
    y = torch.randn(2, 8, 4)

    cells = ndp_cells(x, y)

    assert cells.shape == (2, 8, 3, 5)


def test_observation_encoder_shape() -> None:
    encoder = ObservationBiDimEncoder(
        x_dim=3,
        y_dim=4,
        grid_steps=(2, 2, 2),
        d_model=32,
        n_heads=4,
        latent_dim=16,
    )

    z = encoder(torch.randn(2, 8, 3), torch.randn(2, 8, 4))

    assert z.shape == (2, 16)


def test_observation_encoder_validates_grid() -> None:
    encoder = ObservationBiDimEncoder(x_dim=3, y_dim=4, grid_steps=(2, 2, 2))

    with pytest.raises(ValueError, match="Expected N=8"):
        encoder(torch.randn(2, 7, 3), torch.randn(2, 7, 4))


def test_descriptor_encoder_shape() -> None:
    encoder = DescriptorEncoder(128, latent_dim=16, hidden_dim=32)

    z = encoder(torch.randn(3, 128))

    assert z.shape == (3, 16)


def test_reaction_matrix_encoder_shape() -> None:
    encoder = ReactionMatrixEncoder(5, 4, kinetic_dim=10, latent_dim=16, hidden_dim=32)

    z = encoder(torch.randn(3, 5, 4), kinetic_params=torch.randn(3, 10))

    assert z.shape == (3, 16)
