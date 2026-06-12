from __future__ import annotations

import torch

from chem_jepa.models import (
    ChemicalJEPA,
    DescriptorEncoder,
    LatentPredictor,
    ObservationBiDimEncoder,
    ReactionMatrixEncoder,
)


def test_chemical_jepa_forward_with_prediction_loss() -> None:
    latent_dim = 16
    model = ChemicalJEPA(
        observation_encoder=ObservationBiDimEncoder(
            x_dim=3,
            y_dim=4,
            grid_steps=(2, 2, 2),
            d_model=32,
            n_heads=4,
            latent_dim=latent_dim,
        ),
        descriptor_encoder=DescriptorEncoder(64, latent_dim=latent_dim, hidden_dim=32),
        matrix_encoder=ReactionMatrixEncoder(5, 4, kinetic_dim=10, latent_dim=latent_dim, hidden_dim=32),
        predictor=LatentPredictor(latent_dim, query_dim=3, hidden_dim=32),
        sigreg_weight=0.05,
    )

    output = model(
        obs_x=torch.randn(2, 8, 3),
        obs_y=torch.randn(2, 8, 4),
        descriptors=torch.randn(2, 64),
        reaction_matrix=torch.randn(2, 5, 4),
        kinetic_params=torch.randn(2, 10),
        predict_from="descriptor",
        predict_target="observation",
        query=torch.randn(2, 3),
    )

    assert set(output.latents) == {"observation", "descriptor", "matrix"}
    assert output.prediction is not None
    assert output.prediction.shape == (2, latent_dim)
    assert output.loss is not None
    assert output.loss.total.ndim == 0
