from __future__ import annotations

import glob
import io
from bisect import bisect_right
from pathlib import Path
from typing import Any


def build_dataloader(cfg: Any, split: str | None = None):
    """Build a PyTorch DataLoader from the Hydra config."""
    torch = _require("torch", "Install PyTorch before building DataLoaders.")
    split_name = split or cfg.loader.split
    dataset = build_dataset(cfg, split_name)

    loader_cfg = cfg.loader
    num_workers = int(loader_cfg.num_workers)
    kwargs = {
        "batch_size": int(loader_cfg.batch_size),
        "shuffle": split_name in {"train", "training"},
        "num_workers": num_workers,
        "pin_memory": bool(loader_cfg.pin_memory),
        "drop_last": bool(loader_cfg.drop_last),
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = bool(loader_cfg.persistent_workers)
        kwargs["prefetch_factor"] = int(loader_cfg.prefetch_factor)

    return torch.utils.data.DataLoader(dataset, **kwargs)


def build_dataset(cfg: Any, split: str):
    """Create the configured dataset without downloading anything."""
    name = str(cfg.dataset.name).lower()
    if name in {"imagenet", "imagenet1k", "imagenet-1k"}:
        return _build_imagenet_dataset(cfg, split)
    if name == "cifar10":
        return _build_cifar10_dataset(cfg, split)
    if name == "stl10":
        return _build_stl10_dataset(cfg, split)
    raise ValueError(f"Unsupported dataset: {cfg.dataset.name}")


def _build_imagenet_dataset(cfg: Any, split: str):
    backend = _resolve_imagenet_backend(cfg.dataset, split)
    if backend in {"parquet", "parquet_arrow"}:
        return _build_imagenet_parquet_arrow(cfg, split)
    if backend == "hf_parquet":
        return _build_imagenet_hf_parquet(cfg, split)
    if backend == "imagefolder":
        return _build_imagefolder(cfg, split)
    raise ValueError(f"Unsupported ImageNet backend: {backend}")


def _resolve_imagenet_backend(dataset_cfg: Any, split: str) -> str:
    requested = str(dataset_cfg.backend).lower()
    if requested != "auto":
        return requested

    parquet_pattern = _parquet_pattern(dataset_cfg, split)
    if glob.glob(parquet_pattern):
        return "parquet_arrow"

    image_dir = _imagefolder_dir(dataset_cfg, split)
    if image_dir.exists():
        return "imagefolder"

    raise FileNotFoundError(
        "Could not find local ImageNet data. Checked Parquet pattern "
        f"{parquet_pattern!r} and ImageFolder directory {str(image_dir)!r}."
    )


def _build_imagenet_parquet_arrow(cfg: Any, split: str):
    data_files = sorted(glob.glob(_parquet_pattern(cfg.dataset, split)))
    if not data_files:
        raise FileNotFoundError(f"No Parquet shards matched {_parquet_pattern(cfg.dataset, split)!r}")

    transform = _build_transform(cfg, train=split in {"train", "training"})
    max_samples = cfg.dataset.get("max_samples")
    return ImageNetParquetDataset(
        data_files=data_files,
        image_column=str(cfg.dataset.image_column),
        label_column=str(cfg.dataset.label_column),
        transform=transform,
        max_samples=None if max_samples is None else int(max_samples),
    )


def _build_imagenet_hf_parquet(cfg: Any, split: str):
    datasets = _require(
        "datasets",
        "Install `datasets` to read local ImageNet Parquet shards.",
    )
    data_files = sorted(glob.glob(_parquet_pattern(cfg.dataset, split)))
    if not data_files:
        raise FileNotFoundError(f"No Parquet shards matched {_parquet_pattern(cfg.dataset, split)!r}")

    hf_dataset = datasets.load_dataset(
        "parquet",
        data_files={split: data_files},
        split=split,
        cache_dir=str(cfg.dataset.cache_dir),
    )
    transform = _build_transform(cfg, train=split in {"train", "training"})
    image_column = str(cfg.dataset.image_column)
    label_column = str(cfg.dataset.label_column)

    def transform_batch(batch: dict[str, Any]) -> dict[str, Any]:
        images = batch[image_column]
        labels = batch[label_column]
        single = not isinstance(images, list)
        if single:
            images = [images]
            labels = [labels]
        out = {
            "image": [transform(_decode_image(image)) for image in images],
            "label": labels,
        }
        return {key: value[0] for key, value in out.items()} if single else out

    return hf_dataset.with_transform(transform_batch)


class ImageNetParquetDataset:
    """Map-style ImageNet reader for local Hugging Face Parquet shards."""

    def __init__(
        self,
        data_files: list[str],
        image_column: str,
        label_column: str,
        transform: Any,
        max_samples: int | None = None,
    ) -> None:
        parquet = _require("pyarrow.parquet", "Install pyarrow to read ImageNet Parquet shards.")

        self._parquet = parquet
        self.data_files = [str(path) for path in data_files]
        self.image_column = image_column
        self.label_column = label_column
        self.transform = transform
        self._file_row_counts: list[int] = []
        self._file_row_offsets: list[int] = []
        self._row_group_counts: list[list[int]] = []
        self._row_group_offsets: list[list[int]] = []
        self._parquet_files: dict[int, Any] = {}
        self._last_table: tuple[int, int, Any] | None = None

        total = 0
        for data_file in self.data_files:
            parquet_file = parquet.ParquetFile(data_file)
            row_counts = [
                parquet_file.metadata.row_group(i).num_rows
                for i in range(parquet_file.num_row_groups)
            ]
            offsets = _cumulative_offsets(row_counts)
            self._file_row_offsets.append(total)
            self._file_row_counts.append(sum(row_counts))
            self._row_group_counts.append(row_counts)
            self._row_group_offsets.append(offsets)
            total += sum(row_counts)

        self._length = total if max_samples is None else min(total, max_samples)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        file_idx = bisect_right(self._file_row_offsets, index) - 1
        row_in_file = index - self._file_row_offsets[file_idx]
        row_group_idx = bisect_right(self._row_group_offsets[file_idx], row_in_file) - 1
        row_in_group = row_in_file - self._row_group_offsets[file_idx][row_group_idx]

        table = self._read_row_group(file_idx, row_group_idx)
        row = table.slice(row_in_group, 1)
        image = row.column(self.image_column)[0].as_py()
        label = row.column(self.label_column)[0].as_py()
        return {
            "image": self.transform(_decode_image(image)),
            "label": int(label),
        }

    def _read_row_group(self, file_idx: int, row_group_idx: int):
        if self._last_table is not None:
            cached_file_idx, cached_row_group_idx, cached_table = self._last_table
            if cached_file_idx == file_idx and cached_row_group_idx == row_group_idx:
                return cached_table

        parquet_file = self._parquet_files.get(file_idx)
        if parquet_file is None:
            parquet_file = self._parquet.ParquetFile(self.data_files[file_idx])
            self._parquet_files[file_idx] = parquet_file

        table = parquet_file.read_row_group(row_group_idx, columns=[self.image_column, self.label_column])
        self._last_table = (file_idx, row_group_idx, table)
        return table


def _build_imagefolder(cfg: Any, split: str):
    torchvision = _require("torchvision", "Install torchvision to use ImageFolder datasets.")
    image_dir = _imagefolder_dir(cfg.dataset, split)
    if not image_dir.exists():
        raise FileNotFoundError(f"ImageFolder split directory does not exist: {image_dir}")
    transform = _build_transform(cfg, train=split in {"train", "training"})
    return torchvision.datasets.ImageFolder(root=str(image_dir), transform=transform)


def _build_cifar10_dataset(cfg: Any, split: str):
    torchvision = _require("torchvision", "Install torchvision to use CIFAR-10.")
    transform = _build_transform(cfg, train=split in {"train", "training"})
    train = split in {"train", "training"}
    return torchvision.datasets.CIFAR10(
        root=str(cfg.dataset.root),
        train=train,
        transform=transform,
        download=bool(cfg.dataset.download),
    )


def _build_stl10_dataset(cfg: Any, split: str):
    torchvision = _require("torchvision", "Install torchvision to use STL-10.")
    transform = _build_transform(cfg, train=split in {"train", "training", "unlabeled"})
    stl_split = str(cfg.dataset.get("split", split))
    if split in {"val", "validation"}:
        stl_split = "test"
    return torchvision.datasets.STL10(
        root=str(cfg.dataset.root),
        split=stl_split,
        transform=transform,
        download=bool(cfg.dataset.download),
    )


def _build_transform(cfg: Any, train: bool):
    torchvision = _require("torchvision", "Install torchvision to build image transforms.")
    interpolation = str(cfg.transforms.interpolation).lower()
    interpolation_mode = {
        "bilinear": torchvision.transforms.InterpolationMode.BILINEAR,
        "bicubic": torchvision.transforms.InterpolationMode.BICUBIC,
        "nearest": torchvision.transforms.InterpolationMode.NEAREST,
    }.get(interpolation)
    if interpolation_mode is None:
        raise ValueError(f"Unsupported interpolation mode: {cfg.transforms.interpolation}")

    image_size = int(cfg.transforms.image_size)
    resize_size = int(cfg.transforms.resize_size)
    ops = []
    if train and bool(cfg.transforms.get("train_augment", True)):
        ops.append(torchvision.transforms.RandomResizedCrop(image_size, interpolation=interpolation_mode))
        ops.append(torchvision.transforms.RandomHorizontalFlip())
    else:
        ops.append(torchvision.transforms.Resize(resize_size, interpolation=interpolation_mode))
        ops.append(torchvision.transforms.CenterCrop(image_size))
    ops.append(torchvision.transforms.ToTensor())
    if bool(cfg.transforms.get("normalize", True)):
        ops.append(torchvision.transforms.Normalize(mean=list(cfg.transforms.mean), std=list(cfg.transforms.std)))
    return torchvision.transforms.Compose(ops)


def _decode_image(image: Any):
    if hasattr(image, "convert"):
        return image.convert("RGB")

    pillow = _require("PIL.Image", "Install Pillow to decode image bytes from Parquet shards.")
    if isinstance(image, dict):
        if image.get("bytes") is not None:
            return pillow.open(io.BytesIO(image["bytes"])).convert("RGB")
        if image.get("path") is not None:
            return pillow.open(image["path"]).convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return pillow.open(io.BytesIO(image)).convert("RGB")
    if isinstance(image, str):
        return pillow.open(image).convert("RGB")
    raise TypeError(f"Unsupported image value from dataset: {type(image)!r}")


def _parquet_pattern(dataset_cfg: Any, split: str) -> str:
    split_key = _normalize_split(split)
    glob_name = {
        "train": dataset_cfg.train_glob,
        "val": dataset_cfg.val_glob,
        "test": dataset_cfg.test_glob,
    }[split_key]
    return str(Path(dataset_cfg.parquet_dir) / str(glob_name))


def _imagefolder_dir(dataset_cfg: Any, split: str) -> Path:
    split_key = _normalize_split(split)
    if split_key == "train":
        return Path(dataset_cfg.train_dir)
    if split_key == "val":
        return Path(dataset_cfg.val_dir)
    return Path(dataset_cfg.test_dir)


def _normalize_split(split: str) -> str:
    split_name = split.lower()
    if split_name in {"train", "training"}:
        return "train"
    if split_name in {"val", "valid", "validation"}:
        return "val"
    if split_name == "test":
        return "test"
    raise ValueError(f"Unsupported split: {split}")


def _cumulative_offsets(counts: list[int]) -> list[int]:
    offsets = []
    total = 0
    for count in counts:
        offsets.append(total)
        total += count
    return offsets


def _require(module_name: str, message: str):
    try:
        module = __import__(module_name, fromlist=["*"])
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(f"{message} Missing module: {module_name}") from exc
    return module
