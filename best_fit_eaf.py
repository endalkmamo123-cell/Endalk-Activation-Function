"""Learnable, bounded self-gated EAF candidate."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _inverse_softplus(value: float) -> float:
    return value + math.log(-math.expm1(-value))


class BestFitEAF(nn.Module):
    """Apply a smooth, learnable EAF with unit slope at the origin.

    The activation is ``2*x*sigmoid(beta*x)*(1 + gamma*tanh(kappa*x))``.
    The factor of two normalizes the slope at zero to one; when ``gamma`` is
    zero, this is a normalized Swish variant rather than exact Swish.
    """

    def __init__(
        self,
        initial_beta: float = 1.0,
        initial_gamma: float = 0.1,
        initial_kappa: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(initial_beta) or initial_beta <= 0.0:
            raise ValueError("initial_beta must be finite and greater than zero")
        if not math.isfinite(initial_gamma) or not -1.0 < initial_gamma < 1.0:
            raise ValueError("initial_gamma must be finite and between -1 and 1")
        if not math.isfinite(initial_kappa) or initial_kappa <= 0.0:
            raise ValueError("initial_kappa must be finite and greater than zero")

        self.raw_beta = nn.Parameter(
            torch.tensor(_inverse_softplus(initial_beta))
        )
        self.raw_gamma = nn.Parameter(torch.tensor(math.atanh(initial_gamma)))
        self.raw_kappa = nn.Parameter(
            torch.tensor(_inverse_softplus(initial_kappa))
        )

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta)

    @property
    def gamma(self) -> torch.Tensor:
        return torch.tanh(self.raw_gamma)

    @property
    def kappa(self) -> torch.Tensor:
        return F.softplus(self.raw_kappa)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(x):
            raise TypeError("x must be a floating-point tensor")

        beta = self.beta
        gamma = self.gamma
        kappa = self.kappa
        return 2.0 * x * torch.sigmoid(beta * x) * (
            1.0 + gamma * torch.tanh(kappa * x)
        )
