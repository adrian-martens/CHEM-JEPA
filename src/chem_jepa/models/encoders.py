"""Encoders for chemical JEPA-style multi-view representation learning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def ndp_cells(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Build NDP-style cells ``[x_{n,d}, y_n]`` with shape ``[B, N, D, 1 + S]``."""

    if x.dim() != 3 or y.dim() != 3:
        raise ValueError(f"Expected x and y rank-3 tensors, got {x.shape=} and {y.shape=}")
    if x.shape[:2] != y.shape[:2]:
        raise ValueError(f"x and y must share batch and point axes, got {x.shape=} and {y.shape=}")

    _, _, d_x = x.shape
    x_cell = x.unsqueeze(-1)
    y_rep = y.unsqueeze(2).expand(-1, -1, d_x, -1)
    return torch.cat([x_cell, y_rep], dim=-1)


class MultiHeadAttentionBlock(nn.Module):
    """Residual multi-head self-attention block for one token axis."""

    def __init__(self, embed_dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm(x)
        attn_out, _ = self.attention(h, h, h, key_padding_mask=mask, need_weights=False)
        return x + attn_out


class BiDimensionalAttention(nn.Module):
    """Attention along both axes of a ``[B, N, D, H]`` token grid."""

    def __init__(self, embed_dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.d_attention = MultiHeadAttentionBlock(embed_dim, n_heads, dropout=dropout)
        self.n_attention = MultiHeadAttentionBlock(embed_dim, n_heads, dropout=dropout)
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if tokens.dim() != 4:
            raise ValueError(f"Expected [B, N, D, H] tokens, got {tokens.shape=}")

        batch, n_points, n_dims, hidden = tokens.shape
        d_tokens = tokens.reshape(batch * n_points, n_dims, hidden)
        d_tokens = self.d_attention(d_tokens)
        d_tokens = d_tokens.reshape(batch, n_points, n_dims, hidden)

        n_tokens = tokens.transpose(1, 2).reshape(batch * n_dims, n_points, hidden)
        point_mask = None
        if mask is not None:
            if mask.shape != (batch, n_points):
                raise ValueError(f"Expected mask shape {(batch, n_points)}, got {mask.shape}")
            point_mask = mask.unsqueeze(1).expand(-1, n_dims, -1).reshape(batch * n_dims, n_points)
        n_tokens = self.n_attention(n_tokens, mask=point_mask)
        n_tokens = n_tokens.reshape(batch, n_dims, n_points, hidden).transpose(1, 2)

        return F.gelu(self.out_norm(d_tokens + n_tokens))


class ObservationBiDimEncoder(nn.Module):
    """Encode condition grids and concentration profiles into a reaction latent.

    Inputs:
        x: condition/query grid with shape ``[B, N, D]``
        y: concentration profile with shape ``[B, N, S]``
        mask: optional boolean mask ``[B, N]`` where ``True`` marks missing points
    """

    def __init__(
        self,
        x_dim: int,
        y_dim: int,
        *,
        grid_steps: tuple[int, ...] | None = None,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        latent_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.x_dim = int(x_dim)
        self.y_dim = int(y_dim)
        self.grid_steps = tuple(int(v) for v in grid_steps) if grid_steps is not None else None
        self.n_grid = None if self.grid_steps is None else int(torch.tensor(self.grid_steps).prod())
        self.latent_dim = int(latent_dim)

        self.embed = nn.Linear(1 + self.y_dim, d_model)
        self.layers = nn.ModuleList(
            [BiDimensionalAttention(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.to_latent = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, self.latent_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.shape[-1] != self.x_dim:
            raise ValueError(f"x_dim mismatch: expected {self.x_dim}, got {x.shape[-1]}")
        if y.shape[-1] != self.y_dim:
            raise ValueError(f"y_dim mismatch: expected {self.y_dim}, got {y.shape[-1]}")
        if self.n_grid is not None and x.shape[1] != self.n_grid:
            raise ValueError(f"Expected N={self.n_grid} from grid_steps={self.grid_steps}, got {x.shape[1]}")

        h = self.embed(ndp_cells(x, y))
        for layer in self.layers:
            h = layer(h, mask=mask)

        if mask is None:
            pooled = h.mean(dim=(1, 2))
        else:
            keep = (~mask).to(dtype=h.dtype).unsqueeze(-1).unsqueeze(-1)
            denom = (keep.sum(dim=(1, 2)) * h.shape[2]).clamp_min(1.0)
            pooled = (h * keep).sum(dim=(1, 2)) / denom
        return self.to_latent(pooled)


class DescriptorEncoder(nn.Module):
    """Encode fixed-length cheminformatic descriptor vectors."""

    def __init__(
        self,
        input_dim: int,
        *,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        n_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")

        layers: list[nn.Module] = [nn.LayerNorm(input_dim)]
        in_dim = input_dim
        for _ in range(n_layers):
            layers.extend(
                [
                    nn.Linear(in_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, latent_dim))
        self.net = nn.Sequential(*layers)
        self.latent_dim = int(latent_dim)

    def forward(self, descriptors: torch.Tensor) -> torch.Tensor:
        if descriptors.dim() != 2:
            raise ValueError(f"Expected descriptor tensor [B, F], got {descriptors.shape=}")
        return self.net(descriptors.float())


class ReactionMatrixEncoder(nn.Module):
    """Encode stoichiometric reaction matrices plus optional kinetic parameters."""

    def __init__(
        self,
        n_reactions: int,
        n_species: int,
        *,
        kinetic_dim: int = 0,
        latent_dim: int = 64,
        conv_channels: tuple[int, int] = (32, 64),
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.n_reactions = int(n_reactions)
        self.n_species = int(n_species)
        self.kinetic_dim = int(kinetic_dim)
        self.latent_dim = int(latent_dim)

        c1, c2 = conv_channels
        self.conv = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.net = nn.Sequential(
            nn.Linear(c2 + self.kinetic_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(
        self,
        matrix: torch.Tensor,
        kinetic_params: torch.Tensor | None = None,
    ) -> torch.Tensor:
        expected = (self.n_reactions, self.n_species)
        if matrix.dim() != 3 or tuple(matrix.shape[-2:]) != expected:
            raise ValueError(f"Expected matrix [B, {expected[0]}, {expected[1]}], got {matrix.shape=}")

        h = self.conv(matrix.float().unsqueeze(1))
        h = self.pool(h).flatten(1)

        if self.kinetic_dim:
            if kinetic_params is None:
                raise ValueError("kinetic_params must be provided when kinetic_dim > 0")
            if kinetic_params.shape != (matrix.shape[0], self.kinetic_dim):
                raise ValueError(
                    f"Expected kinetic_params shape {(matrix.shape[0], self.kinetic_dim)}, "
                    f"got {kinetic_params.shape}"
                )
            h = torch.cat([h, kinetic_params.float()], dim=-1)
        elif kinetic_params is not None:
            raise ValueError("kinetic_params were provided but kinetic_dim is 0")

        return self.net(h)
