from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def reconstruction_from_output(output: Any) -> torch.Tensor:
    if isinstance(output, dict):
        return output["reconstruction"]
    if isinstance(output, (tuple, list)) and len(output) >= 1:
        return output[0]
    if torch.is_tensor(output):
        return output
    raise TypeError(f"Unsupported model output: {type(output)!r}")


class ReconstructionLoss(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        self.name = name.lower()

    def forward(self, output: Any, target: torch.Tensor, step: int | None = None) -> dict[str, torch.Tensor]:
        del step
        reconstruction = reconstruction_from_output(output)
        recon_loss = _reconstruction_loss(reconstruction, target, self.name)
        return {
            "loss": recon_loss,
            "recon_loss": recon_loss.detach(),
        }


class VAELoss(nn.Module):
    def __init__(
        self,
        reconstruction: str = "l1",
        beta: float = 1.0,
        beta_start: float = 0.0,
        beta_warmup_steps: int = 0,
    ):
        super().__init__()
        self.reconstruction = reconstruction.lower()
        self.beta = float(beta)
        self.beta_start = float(beta_start)
        self.beta_warmup_steps = int(beta_warmup_steps)

    def forward(self, output: Any, target: torch.Tensor, step: int | None = None) -> dict[str, torch.Tensor]:
        if not isinstance(output, dict):
            raise TypeError("VAELoss expects model output dict with reconstruction, mu, and logvar.")

        reconstruction = output["reconstruction"]
        mu = output["mu"]
        logvar = output["logvar"]

        recon_loss = _reconstruction_loss(reconstruction, target, self.reconstruction)
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        beta = self._beta(step)
        loss = recon_loss + beta * kl_loss

        return {
            "loss": loss,
            "recon_loss": recon_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "beta": torch.as_tensor(beta, device=loss.device),
            "mu_mean": mu.detach().mean(),
            "mu_std": mu.detach().std(),
            "logvar_mean": logvar.detach().mean(),
            "logvar_std": logvar.detach().std(),
        }

    def _beta(self, step: int | None) -> float:
        if self.beta_warmup_steps <= 0 or step is None:
            return self.beta
        progress = min(max(float(step) / float(self.beta_warmup_steps), 0.0), 1.0)
        return self.beta_start + (self.beta - self.beta_start) * progress


def _reconstruction_loss(prediction: torch.Tensor, target: torch.Tensor, name: str) -> torch.Tensor:
    if name == "mse":
        return F.mse_loss(prediction, target, reduction="mean")
    if name == "l1":
        return F.l1_loss(prediction, target, reduction="mean")
    if name == "bce":
        return F.binary_cross_entropy(prediction, target, reduction="mean")
    raise ValueError(f"Unsupported reconstruction loss: {name}")
