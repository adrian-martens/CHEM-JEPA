"""Synthetic smoke training loop for the CHEM-JEPA scaffold."""

from __future__ import annotations

import torch

from chem_jepa.models import (
    ChemicalJEPA,
    DescriptorEncoder,
    LatentPredictor,
    ObservationBiDimEncoder,
    ReactionMatrixEncoder,
)


def main() -> None:
    torch.manual_seed(7)

    batch = 8
    grid_steps = (2, 2, 2)
    n_points = 8
    x_dim = 3
    y_dim = 4
    desc_dim = 128
    n_reactions = 5
    n_species = 4
    kinetic_dim = 10
    latent_dim = 32

    model = ChemicalJEPA(
        observation_encoder=ObservationBiDimEncoder(
            x_dim=x_dim,
            y_dim=y_dim,
            grid_steps=grid_steps,
            d_model=64,
            n_heads=4,
            latent_dim=latent_dim,
        ),
        descriptor_encoder=DescriptorEncoder(desc_dim, latent_dim=latent_dim),
        matrix_encoder=ReactionMatrixEncoder(
            n_reactions,
            n_species,
            kinetic_dim=kinetic_dim,
            latent_dim=latent_dim,
        ),
        predictor=LatentPredictor(latent_dim, query_dim=3),
        sigreg_weight=0.05,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for step in range(5):
        obs_x = torch.rand(batch, n_points, x_dim)
        obs_y = torch.rand(batch, n_points, y_dim)
        descriptors = torch.rand(batch, desc_dim)
        matrix = torch.randn(batch, n_reactions, n_species)
        kinetic = torch.randn(batch, kinetic_dim)
        query = torch.rand(batch, 3)

        output = model(
            obs_x=obs_x,
            obs_y=obs_y,
            descriptors=descriptors,
            reaction_matrix=matrix,
            kinetic_params=kinetic,
            predict_from="descriptor",
            predict_target="observation",
            query=query,
        )
        assert output.loss is not None

        optimizer.zero_grad()
        output.loss.total.backward()
        optimizer.step()
        print(f"step={step} loss={output.loss.total.item():.4f}")


if __name__ == "__main__":
    main()
