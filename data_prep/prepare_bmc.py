"""Build the bmc dataset (Matek et al. 2021 bone-marrow cytomorphology, 21 classes, 224 x 224 RGB).

Download
    "An Expert-Annotated Dataset of Bone Marrow Cytology in Hematologic Malignancies", TCIA,
    doi:10.7937/TCIA.AXH3-T579 (CC BY 4.0): https://doi.org/10.7937/TCIA.AXH3-T579
    The same 171,374 JPGs (250 x 250) are mirrored on Kaggle (the copy this script was run on):
        https://www.kaggle.com/datasets/andrewmvd/bone-marrow-cell-classification

Expected raw layout (--raw, the bone_marrow_cell_dataset folder)
    <class>/<class>_<n>.jpg                  for the small classes (e.g. ABE/ABE_00001.jpg)
    <class>/<range>/<class>_<n>.jpg          for the large ones (e.g. ART/7001-8000/ART_07378.jpg)

Split
    No official split or patient ids exist, so the split is image-level and stratified by class: per class, the
    sorted relative paths are shuffled (Python random, seed 42, one generator shared by the classes in the order
    below) and cut 70 / 10 / 20 into train / validate / test, with at least one image of every class in validate
    and test. One truncated JPG of the release is left out (171,373 images kept). All 21 classes are kept.
    Images are resized (bicubic) to 224 x 224 (short side to 224, then centre crop).

Output (--out): {train,validate,test}.hdf5 with images uint8 [N, 224, 224, 3], labels int32 [N],
paths str [N] (relative to --raw), grouped by class; {split}.json = {class: [relative path, ...]};
stats.json = per-split class counts and the train RGB mean / std.

    python data_prep/prepare_bmc.py --raw bone_marrow_cell_dataset --out data/bmc
"""

from __future__ import annotations

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

CLASSES = ("ABE", "ART", "BAS", "BLA", "EBO", "EOS", "FGC", "HAC", "KSC", "LYI", "LYT",
           "MMZ", "MON", "MYB", "NGB", "NGS", "NIF", "OTH", "PEB", "PLM", "PMO")
IMAGE_SIZE = 224
TRAIN_RATIO, VAL_RATIO = 0.7, 0.1
SEED = 42
EXCLUDE = {"MYB/5001-6000/MYB_05527.jpg"}   # truncated JPG in the release


def make_splits(raw: Path) -> dict[str, dict[str, list[str]]]:
    """{split: {class: [relative path, ...]}}."""
    rng = random.Random(SEED)
    splits = {"train": {}, "validate": {}, "test": {}}
    for c in CLASSES:
        files = sorted(str(p.relative_to(raw)) for p in (raw / c).rglob("*.jpg")
                       if str(p.relative_to(raw)) not in EXCLUDE)
        rng.shuffle(files)
        n = len(files)
        n_val = max(1, int(n * VAL_RATIO))
        n_test = max(1, n - int(n * TRAIN_RATIO) - int(n * VAL_RATIO))
        n_train = n - n_val - n_test
        splits["train"][c] = files[:n_train]
        splits["validate"][c] = files[n_train:n_train + n_val]
        splits["test"][c] = files[n_train + n_val:]
    return splits


def load_image(path: str) -> np.ndarray:
    """RGB, short side resized to IMAGE_SIZE (bicubic), centre crop (a no-op for the square source)."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = IMAGE_SIZE / min(w, h)
    nw, nh = int(round(w * s)), int(round(h * s))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - IMAGE_SIZE) // 2, (nh - IMAGE_SIZE) // 2
    return np.asarray(img.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE)), dtype=np.uint8)


def write_split(raw: Path, out: Path, split: str, by_class: dict[str, list[str]], workers: int):
    """Write one split; returns the per-image mean and mean square of the RGB channels, summed over images."""
    entries = [(p, CLASSES.index(c)) for c in CLASSES for p in by_class[c]]
    n = len(entries)
    s1, s2 = np.zeros(3), np.zeros(3)
    with h5py.File(out / f"{split}.hdf5", "w") as h5, Pool(workers) as pool:
        images = h5.create_dataset("images", (n, IMAGE_SIZE, IMAGE_SIZE, 3), "uint8",
                                   chunks=(1, IMAGE_SIZE, IMAGE_SIZE, 3), compression="gzip", compression_opts=4)
        h5.create_dataset("labels", data=np.array([y for _, y in entries], dtype=np.int32))
        h5.create_dataset("paths", data=[p for p, _ in entries], dtype=h5py.string_dtype())
        h5.attrs.update(class_names=json.dumps(CLASSES), split=split, img_size=IMAGE_SIZE, channels=3)
        for i, arr in enumerate(pool.imap(load_image, [str(raw / p) for p, _ in entries], chunksize=64)):
            images[i] = arr
            x = arr.reshape(-1, 3) / 255.0
            s1 += x.mean(0)
            s2 += (x ** 2).mean(0)
    with (out / f"{split}.json").open("w") as f:
        json.dump(by_class, f, indent=1)
    return s1, s2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, required=True, help="bone_marrow_cell_dataset directory (one folder per class)")
    ap.add_argument("--out", type=Path, default=Path("data/bmc"))
    ap.add_argument("--workers", type=int, default=16, help="processes decoding images")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    stats = {"classes": CLASSES, "counts": {}}
    for split, by_class in make_splits(args.raw).items():
        stats["counts"][split] = {c: len(by_class[c]) for c in CLASSES}
        s1, s2 = write_split(args.raw, args.out, split, by_class, args.workers)
        n = sum(stats["counts"][split].values())
        if split == "train":
            mean = s1 / n
            stats["train_mean"] = mean.round(6).tolist()
            stats["train_std"] = np.sqrt(s2 / n - mean ** 2).round(6).tolist()
        print(f"{split}: {n} images")
    with (args.out / "stats.json").open("w") as f:
        json.dump(stats, f, indent=1)
    print("train mean", stats["train_mean"], "std", stats["train_std"])


if __name__ == "__main__":
    main()
