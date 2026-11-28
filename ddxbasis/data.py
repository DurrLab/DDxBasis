"""Datasets (HDF5) and the per-dataset train / eval transforms.

Every dataset is a directory with one HDF5 file per split, ``train.hdf5``, ``validate.hdf5`` and ``test.hdf5``,
holding

    images   uint8 [N, H, W, 3] (RGB) or [N, H, W, 1] (grayscale)
    labels   int32 [N] class index (single-label) or uint8 [N, C] multi-hot (multi-label)
    paths    str   [N] source file of every image (traceability only)

The ``data_prep/`` scripts build these files. Stored sizes and label encodings:

    skin         256 x 256 RGB, 7 classes, resized to 224 x 224 (bicubic) when read
    pbc          224 x 224 RGB, 8 classes
    bmc          224 x 224 RGB, 21 classes
    chest        256 x 256 grayscale, 15 columns (No Finding + 14 findings). The 'No Finding' column is dropped,
                 a normal film is the all-negative target over the 14 findings.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import torch
import torchvision.transforms as T1
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision.transforms import v2

SPLITS = {"train": "train", "val": "validate", "test": "test"}
BICUBIC = v2.InterpolationMode.BICUBIC


# ---------------------------------------------------------------------------------------------------------------
# Augmentations on PIL images (python ``random``; DataLoader workers seed it per worker)
# ---------------------------------------------------------------------------------------------------------------

class RandomScaleCrop:
    """Crop a square of side round(s * size), s ~ U(scale), reflection-padding when it exceeds the image, then
    resize to size x size."""

    def __init__(self, size: int, scale: Tuple[float, float], interpolation=BICUBIC):
        self.size, self.scale, self.interpolation = size, scale, interpolation

    def __call__(self, img):
        crop = int(round(random.uniform(*self.scale) * self.size))
        w, h = img.size
        if crop > min(h, w):
            img = TF.pad(img, (crop - min(h, w) + 1) // 2 + 1, padding_mode="reflect")
            w, h = img.size
        i, j = random.randint(0, h - crop), random.randint(0, w - crop)
        return TF.resize(TF.crop(img, i, j, crop, crop), [self.size, self.size], self.interpolation)


class RandomReflectRotation:
    """Rotation by U(-degrees, degrees) on a reflection pad, centre-cropped back to the input size."""

    def __init__(self, degrees: float, interpolation=BICUBIC):
        self.degrees, self.interpolation = degrees, interpolation

    def __call__(self, img):
        angle = random.uniform(-self.degrees, self.degrees)
        w, h = img.size
        img = TF.pad(img, int(math.ceil(max(w, h) * (math.sqrt(2) - 1) / 2)) + 1, padding_mode="reflect")
        img = TF.rotate(img, angle, interpolation=self.interpolation)
        pw, ph = img.size
        return TF.crop(img, (ph - h) // 2, (pw - w) // 2, h, w)


class SimulateHair:
    """With probability p, draw n ~ U{num_hairs} cubic Bezier hair strands (80% dark, 20% light)."""

    def __init__(self, num_hairs=(5, 10), width_range=(1, 3), dark_prob=0.8, p=0.2):
        self.num_hairs, self.width_range, self.dark_prob, self.p = num_hairs, width_range, dark_prob, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        img = img.copy()
        draw = ImageDraw.Draw(img)
        w, h = img.size
        for _ in range(random.randint(*self.num_hairs)):
            pts = [(random.randint(-w // 4, w + w // 4), random.randint(-h // 4, h + h // 4)) for _ in range(4)]
            width = random.randint(*self.width_range)
            lo, hi = (10, 60) if random.random() < self.dark_prob else (180, 230)
            color = tuple(random.randint(lo, hi) for _ in range(3))
            draw.line(self._bezier(pts), fill=color, width=width)
        return img

    @staticmethod
    def _bezier(pts, n: int = 60):
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = pts
        out = []
        for i in range(n + 1):
            t = i / n
            u = 1 - t
            out.append((int(u ** 3 * x0 + 3 * u ** 2 * t * x1 + 3 * u * t ** 2 * x2 + t ** 3 * x3),
                        int(u ** 3 * y0 + 3 * u ** 2 * t * y1 + 3 * u * t ** 2 * y2 + t ** 3 * y3)))
        return out


def _to_normalised(mean, std):
    return [v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=mean, std=std)]


# ---------------------------------------------------------------------------------------------------------------
# Per-dataset transforms (input: PIL image as returned by H5Dataset; output: normalised [3, 224, 224] tensor)
# ---------------------------------------------------------------------------------------------------------------

def skin_train(mean, std):
    return v2.Compose([
        RandomScaleCrop(224, (0.7, 1.3)),
        v2.RandomHorizontalFlip(0.5), v2.RandomVerticalFlip(0.5),
        RandomReflectRotation(45),
        SimulateHair(num_hairs=(5, 10), width_range=(1, 3), p=0.2),
        v2.ToImage(),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        v2.RandomApply([v2.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))], p=0.3),
        *_to_normalised(mean, std),
        v2.RandomErasing(p=0.3, scale=(0.02, 0.1)),
    ])


def skin_eval(mean, std):
    return v2.Compose([v2.ToImage(), v2.Resize((224, 224), interpolation=BICUBIC), *_to_normalised(mean, std)])


def cell_train(mean, std):
    """PBC and BMC: 224 px single-cell crops, flips only."""
    return v2.Compose([v2.ToImage(), v2.CenterCrop(224), v2.RandomHorizontalFlip(0.5), v2.RandomVerticalFlip(0.5),
                       *_to_normalised(mean, std)])


def cell_eval(mean, std):
    return v2.Compose([v2.ToImage(), *_to_normalised(mean, std)])


def _rgb(im):
    return im.convert("RGB")


def chest_train(mean, std):
    return T1.Compose([T1.Lambda(_rgb), T1.RandomResizedCrop(224, scale=(0.85, 1.0)),
                       T1.RandomAffine(degrees=5, translate=(0.05, 0.05)), T1.ColorJitter(brightness=0.2, contrast=0.2),
                       T1.ToTensor(), T1.Normalize(mean, std)])


def chest_eval(mean, std):
    return T1.Compose([T1.Lambda(_rgb), T1.Resize(256), T1.CenterCrop(224), T1.ToTensor(), T1.Normalize(mean, std)])


# ---------------------------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetSpec:
    classes: Tuple[str, ...]
    mean: Tuple[float, float, float]          # training-split statistics, pixels in [0, 1]
    std: Tuple[float, float, float]
    train_transform: Callable
    eval_transform: Callable
    multilabel: bool = False
    resize_to: Optional[int] = None           # PIL bicubic resize applied when an image is read
    grayscale: bool = False
    drop_label_columns: int = 0               # leading multi-hot columns that are not targets


IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

DATASETS = {
    "skin": DatasetSpec(
        classes=("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"),
        mean=(0.668798, 0.530202, 0.525113), std=(0.222428, 0.202582, 0.214318),
        train_transform=skin_train, eval_transform=skin_eval, resize_to=224),
    "pbc": DatasetSpec(
        classes=("basophil", "eosinophil", "erythroblast", "ig", "lymphocyte", "monocyte", "neutrophil", "platelet"),
        mean=(0.873501, 0.748239, 0.721404), std=(0.158946, 0.186003, 0.079837),
        train_transform=cell_train, eval_transform=cell_eval),
    "bmc": DatasetSpec(
        classes=("ABE", "ART", "BAS", "BLA", "EBO", "EOS", "FGC", "HAC", "KSC", "LYI", "LYT", "MMZ", "MON", "MYB",
                 "NGB", "NGS", "NIF", "OTH", "PEB", "PLM", "PMO"),
        mean=(0.563017, 0.496025, 0.735245), std=(0.241971, 0.283291, 0.176666),
        train_transform=cell_train, eval_transform=cell_eval),
    "chest": DatasetSpec(
        classes=("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema", "Fibrosis",
                 "Hernia", "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"),
        mean=IMAGENET_MEAN, std=IMAGENET_STD, train_transform=chest_train, eval_transform=chest_eval,
        multilabel=True, grayscale=True, drop_label_columns=1),
}


def read_resize(spec: DatasetSpec, img):
    """Resize applied when a stored image is read (skin: 256 -> 224 bicubic)."""
    if spec.resize_to and img.size != (spec.resize_to,) * 2:
        img = img.resize((spec.resize_to,) * 2, Image.Resampling.BICUBIC)
    return img


def store_resize(name: str, img):
    """An image file as the data_prep scripts store it: skin 256 x 256 RGB (Lanczos), pbc / bmc 224 x 224 RGB
    (short side to 224 bicubic, centre crop), chest 256 x 256 grayscale (Lanczos). No-op on stored images."""
    if name == "chest":
        return img.convert("L").resize((256, 256), Image.Resampling.LANCZOS)
    img = img.convert("RGB")
    if name == "skin":
        return img.resize((256, 256), Image.Resampling.LANCZOS)
    w, h = img.size
    s = 224 / min(w, h)
    nw, nh = int(round(w * s)), int(round(h * s))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - 224) // 2, (nh - 224) // 2
    return img.crop((left, top, left + 224, top + 224))


def load_image(name: str, path: str):
    """An image file -> (normalised eval-transform tensor [3, 224, 224], the stored-size PIL image)."""
    spec = DATASETS[name]
    stored = store_resize(name, Image.open(path))
    return spec.eval_transform(spec.mean, spec.std)(read_resize(spec, stored)), stored


class H5Dataset(Dataset):
    """One split of a dataset directory. Items are (normalised image tensor, target), with the target a class
    index (single-label) or a float multi-hot vector (multi-label)."""

    def __init__(self, name: str, root: str, split: str, train: bool = False):
        self.spec = DATASETS[name]
        self.path = Path(root) / f"{SPLITS[split]}.hdf5"
        tx = self.spec.train_transform if train else self.spec.eval_transform
        self.transform = tx(self.spec.mean, self.spec.std)
        self._h5 = None                                  # opened lazily, one handle per DataLoader worker
        import h5py
        with h5py.File(self.path, "r") as f:
            labels = f["labels"][:]
        if self.spec.multilabel:
            self.labels = torch.from_numpy(labels.astype(np.float32))[:, self.spec.drop_label_columns:].contiguous()
        else:
            self.labels = labels.tolist()
        assert (self.labels.shape[1] if self.spec.multilabel else max(self.labels) + 1) <= len(self.spec.classes)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self._h5 is None:
            import h5py
            self._h5 = h5py.File(self.path, "r")
        arr = self._h5["images"][i]
        img = Image.fromarray(arr[:, :, 0], mode="L") if self.spec.grayscale else Image.fromarray(arr, mode="RGB")
        return self.transform(read_resize(self.spec, img)), self.labels[i]

    def class_counts(self) -> torch.Tensor:
        assert not self.spec.multilabel
        return torch.bincount(torch.as_tensor(self.labels, dtype=torch.long), minlength=len(self.spec.classes))
