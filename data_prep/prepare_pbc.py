"""Build the pbc dataset (peripheral blood cells, Acevedo et al. 2020, 8 classes, 224 x 224 RGB).

Download
    "A dataset for microscopic peripheral blood cell identification for development of automatic recognition
    systems" (17,092 JPGs, about 360 x 363), Mendeley Data, doi:10.17632/snkd93bnjr.1:
        https://data.mendeley.com/datasets/snkd93bnjr/1

Expected raw layout (--raw, the unzipped PBC_dataset_normal_DIB folder)
    basophil/*.jpg  eosinophil/*.jpg  erythroblast/*.jpg  ig/*.jpg
    lymphocyte/*.jpg  monocyte/*.jpg  neutrophil/*.jpg  platelet/*.jpg

Split
    Image-level, per class: the sorted file names are shuffled (Python random, seed 42, one generator shared by
    the classes in the order below) and cut 70 / 10 / 20 into train / validate / test (floor for train and
    validate, the remainder to test). Images are resized (bicubic) so the short side is 224, then centre-cropped.

Output (--out): {train,validate,test}.hdf5 with images uint8 [N, 224, 224, 3], labels int32 [N],
paths str [N] ("<class>/<file>"), grouped by class; plus {split}.json = {class: [file name, ...]}.

    python data_prep/prepare_pbc.py --raw PBC_dataset_normal_DIB --out data/pbc
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

CLASSES = ("basophil", "eosinophil", "erythroblast", "ig", "lymphocyte", "monocyte", "neutrophil", "platelet")
IMAGE_SIZE = 224
TRAIN_RATIO, VAL_RATIO = 0.7, 0.1
SEED = 42


def make_splits(raw: Path) -> dict[str, dict[str, list[str]]]:
    """{split: {class: [file name, ...]}}."""
    rng = random.Random(SEED)
    splits = {"train": {}, "validate": {}, "test": {}}
    for c in CLASSES:
        files = sorted(p.name for p in (raw / c).glob("*.jpg")) + sorted(p.name for p in (raw / c).glob("*.png"))
        rng.shuffle(files)
        n_train, n_val = int(len(files) * TRAIN_RATIO), int(len(files) * VAL_RATIO)
        splits["train"][c] = files[:n_train]
        splits["validate"][c] = files[n_train:n_train + n_val]
        splits["test"][c] = files[n_train + n_val:]
    return splits


def load_image(path: Path) -> np.ndarray:
    """RGB, short side resized to IMAGE_SIZE (bicubic), centre crop."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = IMAGE_SIZE / min(w, h)
    nw, nh = int(round(w * s)), int(round(h * s))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - IMAGE_SIZE) // 2, (nh - IMAGE_SIZE) // 2
    return np.asarray(img.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE)), dtype=np.uint8)


def write_split(raw: Path, out: Path, split: str, by_class: dict[str, list[str]]) -> None:
    entries = [(f"{c}/{name}", CLASSES.index(c)) for c in CLASSES for name in by_class[c]]
    n = len(entries)
    with h5py.File(out / f"{split}.hdf5", "w") as h5:
        images = h5.create_dataset("images", (n, IMAGE_SIZE, IMAGE_SIZE, 3), "uint8",
                                   chunks=(1, IMAGE_SIZE, IMAGE_SIZE, 3), compression="gzip", compression_opts=4)
        h5.create_dataset("labels", data=np.array([y for _, y in entries], dtype=np.int32))
        h5.create_dataset("paths", data=[p for p, _ in entries], dtype=h5py.string_dtype())
        h5.attrs.update(class_names=json.dumps(CLASSES), split=split, img_size=IMAGE_SIZE, channels=3)
        for i, (rel, _) in enumerate(entries):
            images[i] = load_image(raw / rel)
    with (out / f"{split}.json").open("w") as f:
        json.dump(by_class, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, required=True, help="PBC_dataset_normal_DIB directory (one folder per class)")
    ap.add_argument("--out", type=Path, default=Path("data/pbc"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for split, by_class in make_splits(args.raw).items():
        write_split(args.raw, args.out, split, by_class)
        print(f"{split}: {sum(map(len, by_class.values()))} images", {c: len(v) for c, v in by_class.items()})


if __name__ == "__main__":
    main()
