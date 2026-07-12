import torch
import torch.nn as nn

from model.auto_encoder import BottleNeck as BottleNeckBase
from model.auto_encoder import Decoder
from model.auto_encoder import Encoder


class BottleNeck(BottleNeckBase):
    def __init__(self, latent_dim: int, _type: str, image_size: int):
        super().__init__(
            latent_dim=latent_dim,
            _type=_type,
            image_size=image_size
        )

        if _type == "linear":
            self.to_mu = nn.Linear(latent_dim, latent_dim)
            self.to_logvar = nn.Linear(latent_dim, latent_dim)
        elif _type == "spatial":
            self.to_mu = nn.Conv2d(latent_dim, latent_dim, kernel_size=1)
            self.to_logvar = nn.Conv2d(latent_dim, latent_dim, kernel_size=1)
        else:
            raise TypeError("지원하지 않는 BottleNeck 유형입니다.")

    def forward(self, x, sample: bool = True):
        base = super().forward(x)

        mu = self.to_mu(base)
        logvar = self.to_logvar(base)

        if sample:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu

        return z, mu, logvar


class VAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        image_size = int(cfg.transforms.image_size)
        latent_dim = int(cfg.model.latent_dim)
        self.sample = bool(cfg.model.get("sample", True))

        self.encoder = Encoder(image_size=image_size)
        self.bottle_neck = BottleNeck(latent_dim=latent_dim, image_size=image_size, _type=cfg.bottle_neck.type)
        self.decoder = Decoder(latent_dim=latent_dim, image_size=image_size, _type=cfg.bottle_neck.type)

    def forward(self, x):
        x = self.encoder(x)
        z, mu, logvar = self.bottle_neck(x, sample=self.sample)
        x_hat = self.decoder(z)
        return {
            "reconstruction": x_hat,
            "z": z,
            "mu": mu,
            "logvar": logvar,
        }
