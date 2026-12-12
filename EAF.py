"""Context-conditioned EAF activation for environmental forecasting models."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from best_fit_eaf import BestFitEAF


class EAF(nn.Module):
    """Apply EAF with gate, shape, and compression conditioned on context.

    ``context`` is expected to contain concatenated station, seasonal, weather,
    methane-state, and uncertainty features. Its leading dimensions must match
    ``x``; the final dimension is the context feature vector.
    """

    def __init__(
        self,
        context_features: int,
        initial_gamma: float = 1.8,
        initial_beta: float = 0.0625,
    ) -> None:
        super().__init__()
        if context_features <= 0:
            raise ValueError("context_features must be greater than zero")
        if initial_gamma <= 0.0:
            raise ValueError("initial_gamma must be greater than zero")
        if initial_beta <= 0.0:
            raise ValueError("initial_beta must be greater than zero")

        self.context_features = context_features
        self.context_projection = nn.Linear(context_features, 3)
        nn.init.zeros_(self.context_projection.weight)
        nn.init.zeros_(self.context_projection.bias)

        self.raw_gamma_base = nn.Parameter(
            torch.tensor(math.log(math.expm1(initial_gamma)))
        )
        self.raw_beta_base = nn.Parameter(
            torch.tensor(math.log(math.expm1(initial_beta)))
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0 or context.ndim != x.ndim:
            raise ValueError("x and context must have matching leading dimensions")
        if x.shape[:-1] != context.shape[:-1]:
            raise ValueError("x and context leading dimensions must match")
        if context.shape[-1] != self.context_features:
            raise ValueError(
                f"context must have {self.context_features} features in its last dimension"
            )
        if not torch.is_floating_point(x) or not torch.is_floating_point(context):
            raise TypeError("x and context must be floating-point tensors")

        gate_logits, gamma_offset, beta_offset = self.context_projection(
            context
        ).unbind(dim=-1)
        gate = torch.sigmoid(gate_logits).unsqueeze(-1)
        gamma = F.softplus(self.raw_gamma_base + gamma_offset).unsqueeze(-1)
        beta = F.softplus(self.raw_beta_base + beta_offset).unsqueeze(-1)

        return (
            gate
            * x
            * torch.special.ndtr(gamma * x)
            / torch.sqrt(1.0 + beta * x.square())
        )


__all__ = ["EAF", "BestFitEAF"]
