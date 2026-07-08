from __future__ import annotations

import time
import logging
import warnings
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

from model.auto_encoder import AutoEncoder
from util.data import build_dataloader

LOG = logging.getLogger("util.train")


def main() -> None:
    hydra = _require("hydra", "Install hydra-core before running the train CLI.")
    omega = _require("omegaconf", "Install omegaconf before running the train CLI.")

    @hydra.main(version_base="1.3", config_path="../../conf", config_name="auto_encoder/imagenet_batch_256_latent_256")
    def run(cfg: Any) -> None:
        configure_runtime_logging(cfg)
        wandb_run = init_wandb(cfg)
        try:
            LOG.info("Resolved config:\n%s", omega.OmegaConf.to_yaml(cfg, resolve=True))
            train(cfg, wandb_run=wandb_run)
        finally:
            if wandb_run is not None:
                wandb_run.finish()

    run()


def configure_runtime_logging(cfg: Any) -> None:
    logging_cfg = cfg.get("logging")
    if logging_cfg is not None and logging_cfg.get("level") is not None:
        logging.getLogger().setLevel(str(logging_cfg.level).upper())

    if logging_cfg is not None and bool(logging_cfg.get("suppress_pil_warnings", False)):
        warnings.filterwarnings("ignore", message="Corrupt EXIF data.*")
        warnings.filterwarnings("ignore", message="Truncated File Read.*")
        warnings.filterwarnings("ignore", message="Metadata Warning.*")


def train(cfg: Any, wandb_run: Any = None) -> None:
    torch.manual_seed(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = build_dataloader(cfg, split=str(cfg.loader.split))
    val_loader = build_dataloader(cfg, split="val")
    dataset = loader.dataset
    val_dataset = val_loader.dataset
    
    LOG.info("Dataset type: %s", type(dataset).__name__)
    try:
        LOG.info("Dataset size: %s", f"{len(dataset):,}")
    
    except TypeError:
        LOG.info("Dataset size: unknown")
    
    LOG.info("Validation dataset type: %s", type(val_dataset).__name__)
    try:
        LOG.info("Validation dataset size: %s", f"{len(val_dataset):,}")
    
    except TypeError:
        LOG.info("Validation dataset size: unknown")
    
    LOG.info("Device: %s", device)

    model = build_model(cfg).to(device)
    criterion = build_loss(cfg)
    optimizer = build_optimizer(cfg, model)
    if wandb_run is not None and bool(cfg.wandb.get("log_model", False)):
        wandb_run.watch(model, log="all", log_freq=int(cfg.train.log_every))

    global_step = 0
    max_steps = int(cfg.train.max_steps)
    log_every = int(cfg.train.log_every)
    log_every_time = 0.
    eval_every_steps = int(cfg.train.eval_every_steps)

    while global_step < max_steps:
        for batch in loader:
            start = time.time()
            loss_value, global_step = train_one_step(
                model=model,
                batch=batch,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                global_step=global_step,
            )
            log_every_time += time.time() - start

            if wandb_run is not None:
                wandb_run.log({ "train/loss": loss_value }, step=global_step)

            if global_step % log_every == 0:
                LOG.info(f"step={global_step}/{max_steps} loss={loss_value:.6f} time={log_every_time:.6f}")
                log_every_time = 0.

            if global_step % eval_every_steps == 0 or global_step >= max_steps:
                val_loss = validate(
                    model=model,
                    loader=val_loader,
                    criterion=criterion,
                    device=device
                )
                
                LOG.info(f"step={global_step}/{max_steps} val_loss={val_loss:.6f}")

                if wandb_run is not None:
                    wandb_run.log({ "val/loss": val_loss }, step=global_step)

            if should_save_checkpoint(cfg, global_step, max_steps):
                save_checkpoint(
                    cfg=cfg,
                    model=model,
                    optimizer=optimizer,
                    step=global_step,
                    final=global_step >= max_steps,
                )

            if global_step >= max_steps:
                break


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


def init_wandb(cfg: Any):
    wandb_cfg = cfg.get("wandb")
    if wandb_cfg is None or not bool(wandb_cfg.enabled):
        return None

    wandb = _require("wandb", "Install wandb before enabling W&B logging.")
    omega = _require("omegaconf", "Install omegaconf before enabling W&B logging.")
    config = omega.OmegaConf.to_container(cfg, resolve=True)
    wandb_dir = Path(str(wandb_cfg.dir)).expanduser()
    wandb_dir.mkdir(parents=True, exist_ok=True)
    init_kwargs = {
        "project": str(wandb_cfg.project),
        "config": config,
        "mode": str(wandb_cfg.mode),
        "dir": str(wandb_dir),
        "settings": wandb.Settings(
            console=_wandb_console_value(wandb_cfg.console),
            capture_loggers=omega.OmegaConf.to_container(wandb_cfg.capture_loggers, resolve=True),
        ),
    }
    if wandb_cfg.get("entity") is not None:
        init_kwargs["entity"] = str(wandb_cfg.entity)
    if wandb_cfg.get("name") is not None:
        init_kwargs["name"] = str(wandb_cfg.name)
    if wandb_cfg.get("tags"):
        init_kwargs["tags"] = list(wandb_cfg.tags)
    return wandb.init(**init_kwargs)


def _wandb_console_value(value: Any) -> str:
    if isinstance(value, bool):
        return "auto" if value else "off"
    return str(value)


def should_save_checkpoint(cfg: Any, step: int, max_steps: int) -> bool:
    checkpoint_cfg = cfg.get("checkpoint")
    if checkpoint_cfg is None or not bool(checkpoint_cfg.get("enabled", True)):
        return False
    if step >= max_steps:
        return True
    save_every_steps = int(checkpoint_cfg.get("save_every_steps", 0))
    return save_every_steps > 0 and step % save_every_steps == 0


def save_checkpoint(
    cfg: Any,
    model: nn.Module,
    optimizer: optim.Optimizer,
    step: int,
    final: bool = False,
) -> None:
    checkpoint_cfg = cfg.get("checkpoint")
    checkpoint_dir = Path(str(checkpoint_cfg.get("dir", "checkpoints")))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    omega = _require("omegaconf", "Install omegaconf before saving checkpoints.")
    payload = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": omega.OmegaConf.to_container(cfg, resolve=True),
    }

    step_path = checkpoint_dir / f"step_{step:08d}.pt"
    torch.save(payload, step_path)
    LOG.info("Saved checkpoint: %s", step_path)

    if final:
        final_path = checkpoint_dir / "final.pt"
        torch.save(payload, final_path)
        LOG.info("Saved final checkpoint: %s", final_path)

    if bool(checkpoint_cfg.get("save_latest", True)):
        latest_path = checkpoint_dir / "latest.pt"
        torch.save(payload, latest_path)


def train_one_step(
    model: nn.Module,
    batch: Any,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    global_step: int,
) -> tuple[float, int]:
    model.train()
    images, _ = _extract_batch(batch)
    images = images.to(device, non_blocking=True)

    optimizer.zero_grad()
    reconstructed, _ = model(images)
    loss = criterion(reconstructed, images)
    loss.backward()
    optimizer.step()

    return float(loss.item()), global_step + 1


def validate(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():
        for batch in loader:
            images, _ = _extract_batch(batch)
            images = images.to(device, non_blocking=True)

            reconstructed, _ = model(images)
            loss = criterion(reconstructed, images)

            total_loss += float(loss.item())
            total_batches += 1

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
