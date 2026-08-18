from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset


CLASS_NAMES = [
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
]

CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
KERAS_BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)
TORCH_RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
TORCH_RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def canonical_class_name(folder_name: str) -> str:
    """Map Kaggle's long train/valid folder names and short test names together."""
    name = folder_name.lower()
    if name == "normal":
        return "normal"
    if name.startswith("adenocarcinoma"):
        return "adenocarcinoma"
    if name.startswith("large.cell.carcinoma"):
        return "large.cell.carcinoma"
    if name.startswith("squamous.cell.carcinoma"):
        return "squamous.cell.carcinoma"
    raise ValueError(f"Unknown ChestCT class folder: {folder_name}")


def _resize_filter():
    if hasattr(Image, "Resampling"):
        return Image.Resampling.BILINEAR
    return Image.BILINEAR


def _random_resized_crop(image: Image.Image, min_scale: float, max_scale: float) -> Image.Image:
    width, height = image.size
    scale = float(np.random.uniform(min_scale, max_scale))
    crop_width = max(1, int(width * scale))
    crop_height = max(1, int(height * scale))
    if crop_width >= width and crop_height >= height:
        return image
    left = int(np.random.randint(0, width - crop_width + 1))
    top = int(np.random.randint(0, height - crop_height + 1))
    return image.crop((left, top, left + crop_width, top + crop_height))


def augment_image(image: Image.Image, augment: str) -> Image.Image:
    if augment == "none":
        return image
    if augment not in {"light", "strong"}:
        raise ValueError(f"Unsupported augmentation mode: {augment}")

    if np.random.rand() < 0.5:
        image = ImageOps.mirror(image)

    if augment == "light":
        crop_min, angle, jitter = 0.92, 8.0, 0.08
    else:
        crop_min, angle, jitter = 0.85, 14.0, 0.15

    if np.random.rand() < 0.65:
        image = _random_resized_crop(image, crop_min, 1.0)
    if np.random.rand() < 0.75:
        rotation = float(np.random.uniform(-angle, angle))
        image = image.rotate(rotation, resample=_resize_filter(), fillcolor=(0, 0, 0))
    if np.random.rand() < 0.60:
        factor = float(np.random.uniform(1.0 - jitter, 1.0 + jitter))
        image = ImageEnhance.Contrast(image).enhance(factor)
    if np.random.rand() < 0.40:
        factor = float(np.random.uniform(1.0 - jitter, 1.0 + jitter))
        image = ImageEnhance.Brightness(image).enhance(factor)
    return image


def preprocess_image(
    path: Path,
    image_size: int,
    preprocess: str,
    augment: str = "none",
) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    image = augment_image(image, augment)
    image = image.resize((image_size, image_size), _resize_filter())
    arr = np.asarray(image).astype(np.float32)

    if preprocess == "keras":
        # Matches tf.keras.applications.resnet50.preprocess_input(mode="caffe").
        arr = arr[:, :, ::-1]
        arr = arr - KERAS_BGR_MEAN
    elif preprocess == "torch":
        arr = arr / 255.0
        arr = (arr - TORCH_RGB_MEAN) / TORCH_RGB_STD
    elif preprocess == "zero_one":
        arr = arr / 255.0
    else:
        raise ValueError(f"Unsupported preprocess mode: {preprocess}")

    arr = np.ascontiguousarray(arr.transpose(2, 0, 1))
    return torch.from_numpy(arr)


class ChestCTDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        split: str,
        image_size: int = 350,
        preprocess: str = "keras",
        augment: str = "none",
        limit_per_class: Optional[int] = None,
        fraction: Optional[float] = None,
        subset_seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.image_size = image_size
        self.preprocess = preprocess
        self.augment = augment
        self.samples = self._collect_samples(limit_per_class, fraction, subset_seed)

        if not self.samples:
            raise RuntimeError(f"No images found in {self.data_dir / split}")

    def _collect_samples(
        self,
        limit_per_class: Optional[int],
        fraction: Optional[float],
        subset_seed: int,
    ) -> List[Tuple[Path, int]]:
        split_dir = self.data_dir / self.split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split directory: {split_dir}")
        if fraction is not None and not (0.0 < float(fraction) <= 1.0):
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")

        samples_by_class: Dict[int, List[Path]] = {idx: [] for idx in range(len(CLASS_NAMES))}
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            label_name = canonical_class_name(class_dir.name)
            label = CLASS_TO_INDEX[label_name]
            paths = [
                p
                for p in sorted(class_dir.iterdir())
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            ]
            if limit_per_class is not None:
                paths = paths[:limit_per_class]
            if fraction is not None and float(fraction) < 1.0 and paths:
                keep_count = max(1, int(round(len(paths) * float(fraction))))
                rng = np.random.default_rng(int(subset_seed) + label * 1009)
                # A fixed per-class permutation makes fractions nested for a
                # common subset seed: 20% is a prefix of 50%, which is a prefix
                # of 60% and 80%.  Independent ``choice`` calls do not guarantee
                # this property.
                selected = np.sort(rng.permutation(len(paths))[:keep_count])
                paths = [paths[int(index)] for index in selected]
            samples_by_class[label].extend(paths)

        samples: List[Tuple[Path, int]] = []
        for label in range(len(CLASS_NAMES)):
            samples.extend((path, label) for path in samples_by_class[label])
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = preprocess_image(path, self.image_size, self.preprocess, self.augment)
        return image, int(label), str(path)


def describe_split(data_dir: str, split: str) -> Dict[str, int]:
    dataset = ChestCTDataset(data_dir=data_dir, split=split)
    counts = {name: 0 for name in CLASS_NAMES}
    for _, label in dataset.samples:
        counts[CLASS_NAMES[label]] += 1
    return counts


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed + worker_id)


def make_dataloaders(
    data_dir: str,
    image_size: int,
    preprocess: str,
    batch_size: int,
    num_workers: int,
    limit_per_class: Optional[int],
    augment: str,
    pin_memory: bool,
    train_fraction: float = 1.0,
    subset_seed: int = 42,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, DataLoader]:
    loaders: Dict[str, DataLoader] = {}
    for split in ("train", "valid", "test"):
        dataset = ChestCTDataset(
            data_dir=data_dir,
            split=split,
            image_size=image_size,
            preprocess=preprocess,
            augment=augment if split == "train" else "none",
            limit_per_class=limit_per_class,
            fraction=train_fraction if split == "train" else None,
            subset_seed=subset_seed,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker if num_workers > 0 else None,
            generator=generator if split == "train" else None,
        )
    return loaders


def class_counts(dataset: Dataset) -> Dict[str, int]:
    counts = {name: 0 for name in CLASS_NAMES}
    samples: Iterable[Tuple[Path, int]] = getattr(dataset, "samples", [])
    for _, label in samples:
        counts[CLASS_NAMES[int(label)]] += 1
    return counts
