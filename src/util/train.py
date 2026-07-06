from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

from model.auto_encoder import AutoEncoder
from util.data import build_dataloader


def main() -> None:
    hydra = _require("hydra", "Install hydra-core before running the train CLI.")
    omega = _require("omegaconf", "Install omegaconf before running the train CLI.")

    @hydra.main(version_base="1.3", config_path="../../conf", config_name="auto_encoder")
    def run(cfg: Any) -> None:
        print("Resolved config:")
        print(omega.OmegaConf.to_yaml(cfg, resolve=True))
        train(cfg)

    run()


def train(cfg: Any) -> None:
    torch.manual_seed(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = build_dataloader(cfg, split=str(cfg.loader.split))
    dataset = loader.dataset
    print(f"Dataset type: {type(dataset).__name__}")
    try:
        print(f"Dataset size: {len(dataset):,}")
    except TypeError:
        print("Dataset size: unknown")
    print(f"Device: {device}")

    model = build_model(cfg).to(device)
    criterion = build_loss(cfg)
    optimizer = build_optimizer(cfg, model)

    for epoch in range(int(cfg.train.epochs)):
        avg_loss = train_one_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            max_batches=cfg.train.get("max_batches"),
            log_every=int(cfg.train.log_every),
        )
        print(f"Epoch {epoch + 1}: loss={avg_loss:.6f}")


def build_model(cfg: Any) -> nn.Module:
    return AutoEncoder(cfg)


def build_loss(cfg: Any) -> nn.Module:
    name = str(cfg.loss.name).lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "l1":
        return nn.L1Loss()
    raise ValueError(f"Unsupported loss: {cfg.loss.name}")


def build_optimizer(cfg: Any, model: nn.Module) -> optim.Optimizer:
    name = str(cfg.optimizer.name).lower()
    lr = float(cfg.optimizer.lr)
    if name == "adam":
        return optim.Adam(model.parameters(), lr=lr)
    if name == "adamw":
        return optim.AdamW(model.parameters(), lr=lr)
    if name == "sgd":
        return optim.SGD(model.parameters(), lr=lr, momentum=float(cfg.optimizer.momentum))
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer.name}")


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    max_batches: int | None,
    log_every: int,
) -> float:
    model.train()
    total_loss = 0.0
    total_batches = 0

    for batch_idx, batch in enumerate(loader):
        images, _ = _extract_batch(batch)
        images = images.to(device)

        optimizer.zero_grad()
        reconstructed, latent = model(images)
        loss = criterion(reconstructed, images)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        total_batches += 1

        if batch_idx % log_every == 0:
            print(
                f"epoch={epoch + 1} batch={batch_idx} "
                f"images={tuple(images.shape)} reconstructed={tuple(reconstructed.shape)} "
                f"latent={tuple(latent.shape)} loss={loss.item():.6f}"
            )

        if max_batches is not None and batch_idx + 1 >= int(max_batches):
            break

    return total_loss / max(total_batches, 1)


def _extract_batch(batch: Any):
    if isinstance(batch, dict):
        return batch["image"], batch["label"]
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[0], batch[1]
    raise TypeError(f"Unsupported batch format: {type(batch)!r}")


def _require(module_name: str, message: str):
    try:
        return __import__(module_name, fromlist=["*"])
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(f"{message} Missing module: {module_name}") from exc


if __name__ == "__main__":
    main()
