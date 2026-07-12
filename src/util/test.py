from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from model.auto_encoder import AutoEncoder
from model.loss import ReconstructionLoss
from model.loss import VAELoss
from model.loss import reconstruction_from_output
from model.vae import VAE
from util.data import _build_transform, build_dataloader

LOG = logging.getLogger("util.test")


def main() -> None:
    hydra = _require("hydra", "Install hydra-core before running the test CLI.")
    omega = _require("omegaconf", "Install omegaconf before running the test CLI.")

    @hydra.main(version_base="1.3", config_path="../../conf", config_name="auto_encoder/imagenet_batch_256_latent_256")
    def run(cfg: Any) -> None:
        logging_cfg = cfg.get("logging")
        if logging_cfg is not None and logging_cfg.get("level") is not None:
            logging.getLogger().setLevel(str(logging_cfg.level).upper())

        test_cfg = cfg.get("test", {})
        checkpoint_path = Path(str(test_cfg.get("checkpoint", "checkpoints/latest.pt"))).expanduser()
        split = str(test_cfg.get("split", "val"))
        max_batches = test_cfg.get("max_batches", 16)
        output_dir = Path(str(test_cfg.get("output_dir", "test_outputs"))).expanduser()
        save_images = bool(test_cfg.get("save_images", True))
        num_images = int(test_cfg.get("num_images", 8))
        image_path = test_cfg.get("image_path")

        LOG.info("Resolved config:\n%s", omega.OmegaConf.to_yaml(cfg, resolve=True))
        if image_path is not None:
            result = reconstruct_image_checkpoint(
                cfg=cfg,
                checkpoint_path=checkpoint_path,
                image_path=Path(str(image_path)).expanduser(),
                output_dir=output_dir,
            )
            LOG.info(
                "checkpoint=%s image=%s step=%s output=%s",
                checkpoint_path,
                image_path,
                result["step"],
                result["output_path"],
            )
            return

        result = evaluate_checkpoint(
            cfg=cfg,
            checkpoint_path=checkpoint_path,
            split=split,
            max_batches=None if max_batches is None else int(max_batches),
            output_dir=output_dir,
            save_images=save_images,
            num_images=num_images,
        )
        LOG.info(
            "checkpoint=%s split=%s step=%s loss=%.6f batches=%s",
            checkpoint_path,
            split,
            result["step"],
            result["loss"],
            result["batches"],
        )

    run()


def evaluate_checkpoint(
    cfg: Any,
    checkpoint_path: Path,
    split: str,
    max_batches: int | None,
    output_dir: Path,
    save_images: bool,
    num_images: int,
) -> dict[str, Any]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_dataloader(cfg, split=split)
    model = build_model(cfg).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(_checkpoint_model_state(checkpoint))
    model.eval()

    criterion = build_loss(cfg)
    loss, batches, preview = evaluate(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        max_batches=max_batches,
        num_preview_images=num_images if save_images else 0,
    )

    if save_images and preview is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_reconstruction_grid(
            originals=preview["originals"],
            reconstructions=preview["reconstructions"],
            output_path=output_dir / "reconstructions.png",
        )

    return {
        "loss": loss,
        "batches": batches,
        "step": _checkpoint_step(checkpoint),
    }


def reconstruct_image_checkpoint(
    cfg: Any,
    checkpoint_path: Path,
    image_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(_checkpoint_model_state(checkpoint))
    model.eval()

    image = load_image(image_path)
    transform = _build_transform(cfg, train=False)
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        reconstructed = reconstruction_from_output(output)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_path.stem}_reconstruction.png"
    save_reconstruction_grid(
        originals=input_tensor.detach().cpu(),
        reconstructions=reconstructed.detach().cpu(),
        output_path=output_path,
    )
    return {
        "step": _checkpoint_step(checkpoint),
        "output_path": output_path,
    }


def build_model(cfg: Any) -> nn.Module:
    model_type = str(cfg.model.get("type", "auto_encoder")).lower()
    if model_type in {"auto_encoder", "ae"}:
        return AutoEncoder(cfg)
    if model_type == "vae":
        return VAE(cfg)
    raise ValueError(f"Unsupported model type: {model_type}")


def build_loss(cfg: Any) -> nn.Module:
    name = str(cfg.loss.name).lower()
    if name == "vae":
        return VAELoss(
            reconstruction=str(cfg.loss.get("reconstruction", "l1")),
            beta=float(cfg.loss.get("beta", 1.0)),
            beta_start=float(cfg.loss.get("beta_start", 0.0)),
            beta_warmup_steps=int(cfg.loss.get("beta_warmup_steps", 0)),
        )
    if name == "mse":
        return ReconstructionLoss("mse")
    if name == "l1":
        return ReconstructionLoss("l1")
    if name == "bce":
        return ReconstructionLoss("bce")
    raise ValueError(f"Unsupported loss: {cfg.loss.name}")


def evaluate(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
    num_preview_images: int = 0,
) -> tuple[float, int, dict[str, torch.Tensor] | None]:
    total_loss = 0.0
    total_batches = 0
    preview: dict[str, torch.Tensor] | None = None

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            images, _ = _extract_batch(batch)
            images = images.to(device, non_blocking=True)

            output = model(images)
            losses = criterion(output, images)
            loss = losses["loss"]
            reconstructed = reconstruction_from_output(output)

            total_loss += float(loss.item())
            total_batches += 1

            if preview is None and num_preview_images > 0:
                count = min(num_preview_images, images.shape[0])
                preview = {
                    "originals": images[:count].detach().cpu(),
                    "reconstructions": reconstructed[:count].detach().cpu(),
                }

            if max_batches is not None and batch_idx + 1 >= max_batches:
                break

    return total_loss / max(total_batches, 1), total_batches, preview


def save_reconstruction_grid(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
    output_path: Path,
) -> None:
    torchvision_utils = _require("torchvision.utils", "Install torchvision to save image grids.")
    pairs = torch.stack([originals, reconstructions], dim=1).flatten(0, 1)
    pairs = pairs.clamp(0, 1)
    torchvision_utils.save_image(pairs, str(output_path), nrow=2)
    LOG.info("Saved reconstruction grid: %s", output_path)


def load_image(image_path: Path):
    pillow = _require("PIL.Image", "Install Pillow to load external images.")
    return pillow.open(image_path).convert("RGB")


def _checkpoint_model_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint["model"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError(f"Unsupported checkpoint format: {type(checkpoint)!r}")


def _checkpoint_step(checkpoint: Any) -> int | None:
    if isinstance(checkpoint, dict) and "step" in checkpoint:
        return int(checkpoint["step"])
    return None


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
