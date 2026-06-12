"""JEPA-style model wiring for chemical reaction views."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from chem_jepa.models.encoders import DescriptorEncoder, ObservationBiDimEncoder, ReactionMatrixEncoder
from chem_jepa.models.losses import JEPALoss, jepa_loss


@dataclass(frozen=True)
class JEPAOutput:
    """Output bundle for a CHEM-JEPA forward pass."""

    latents: dict[str, torch.Tensor]
    prediction: torch.Tensor | None
    loss: JEPALoss | None


class LatentPredictor(nn.Module):
    """Predict a target latent or scalar task output from a source latent and query."""

    def __init__(
        self,
        latent_dim: int,
        *,
        query_dim: int = 0,
        output_dim: int | None = None,
        hidden_dim: int = 256,
        n_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")

        self.latent_dim = int(latent_dim)
        self.query_dim = int(query_dim)
        self.output_dim = int(output_dim or latent_dim)

        layers: list[nn.Module] = []
        in_dim = self.latent_dim + self.query_dim
        for _ in range(n_layers):
            layers.extend(
                [
                    nn.Linear(in_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, self.output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, latent: torch.Tensor, query: torch.Tensor | None = None) -> torch.Tensor:
        if latent.dim() != 2 or latent.shape[-1] != self.latent_dim:
            raise ValueError(f"Expected latent [B, {self.latent_dim}], got {latent.shape=}")

        if self.query_dim:
            if query is None:
                raise ValueError("query must be provided when query_dim > 0")
            if query.shape != (latent.shape[0], self.query_dim):
                raise ValueError(f"Expected query shape {(latent.shape[0], self.query_dim)}, got {query.shape}")
            x = torch.cat([latent, query.float()], dim=-1)
        else:
            if query is not None:
                raise ValueError("query was provided but query_dim is 0")
            x = latent
        return self.net(x)


class ChemicalJEPA(nn.Module):
    """Multi-view JEPA scaffold for chemical reaction representation learning."""

    def __init__(
        self,
        *,
        observation_encoder: ObservationBiDimEncoder | None = None,
        descriptor_encoder: DescriptorEncoder | None = None,
        matrix_encoder: ReactionMatrixEncoder | None = None,
        predictor: LatentPredictor | None = None,
        sigreg_weight: float = 1.0,
        alignment_weight: float = 1.0,
        prediction_weight: float = 1.0,
    ):
        super().__init__()
        self.observation_encoder = observation_encoder
        self.descriptor_encoder = descriptor_encoder
        self.matrix_encoder = matrix_encoder
        self.predictor = predictor
        self.sigreg_weight = float(sigreg_weight)
        self.alignment_weight = float(alignment_weight)
        self.prediction_weight = float(prediction_weight)

        if not any([observation_encoder, descriptor_encoder, matrix_encoder]):
            raise ValueError("At least one encoder must be provided")

    def encode_views(
        self,
        *,
        obs_x: torch.Tensor | None = None,
        obs_y: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
        descriptors: torch.Tensor | None = None,
        reaction_matrix: torch.Tensor | None = None,
        kinetic_params: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode all supplied reaction views into a shared latent dictionary."""

        latents: dict[str, torch.Tensor] = {}
        if obs_x is not None or obs_y is not None:
            if self.observation_encoder is None:
                raise ValueError("Observation inputs were provided but no observation_encoder is configured")
            if obs_x is None or obs_y is None:
                raise ValueError("obs_x and obs_y must be provided together")
            latents["observation"] = self.observation_encoder(obs_x, obs_y, mask=obs_mask)

        if descriptors is not None:
            if self.descriptor_encoder is None:
                raise ValueError("descriptors were provided but no descriptor_encoder is configured")
            latents["descriptor"] = self.descriptor_encoder(descriptors)

        if reaction_matrix is not None:
            if self.matrix_encoder is None:
                raise ValueError("reaction_matrix was provided but no matrix_encoder is configured")
            latents["matrix"] = self.matrix_encoder(reaction_matrix, kinetic_params=kinetic_params)

        if not latents:
            raise ValueError("No view inputs were provided")
        return latents

    def forward(
        self,
        *,
        obs_x: torch.Tensor | None = None,
        obs_y: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
        descriptors: torch.Tensor | None = None,
        reaction_matrix: torch.Tensor | None = None,
        kinetic_params: torch.Tensor | None = None,
        predict_from: str | None = None,
        predict_target: str | torch.Tensor | None = None,
        query: torch.Tensor | None = None,
        compute_loss: bool = True,
    ) -> JEPAOutput:
        latents = self.encode_views(
            obs_x=obs_x,
            obs_y=obs_y,
            obs_mask=obs_mask,
            descriptors=descriptors,
            reaction_matrix=reaction_matrix,
            kinetic_params=kinetic_params,
        )

        prediction = None
        target = None
        if predict_from is not None:
            if self.predictor is None:
                raise ValueError("predict_from was provided but no predictor is configured")
            if predict_from not in latents:
                raise KeyError(f"Unknown source latent {predict_from!r}; available={sorted(latents)}")
            prediction = self.predictor(latents[predict_from], query=query)

            if isinstance(predict_target, str):
                if predict_target not in latents:
                    raise KeyError(f"Unknown target latent {predict_target!r}; available={sorted(latents)}")
                target = latents[predict_target]
            else:
                target = predict_target

        loss = None
        if compute_loss:
            loss = jepa_loss(
                latents,
                prediction=prediction,
                prediction_target=target,
                alignment_weight=self.alignment_weight,
                prediction_weight=self.prediction_weight,
                sigreg_weight=self.sigreg_weight,
            )
        return JEPAOutput(latents=latents, prediction=prediction, loss=loss)
