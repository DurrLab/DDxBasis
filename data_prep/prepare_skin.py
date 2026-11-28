"""Build the skin dataset (ISIC 2018 Task 3, 7 classes, 256 x 256 RGB).

Download
    ISIC 2018 Task 3 training, validation and test images with their ground-truth CSVs:
        https://challenge.isic-archive.com/data/#2018
    ISIC 2019 training metadata (only the lesion_id column is used):
        https://isic-challenge-data.s3.amazonaws.com/2019/ISIC_2019_Training_Metadata.csv

Expected raw layout (--raw)
    ISIC2018_Task3_Training_GroundTruth.csv     ISIC2018_Task3_Training_Input/*.jpg
    ISIC2018_Task3_Validation_GroundTruth.csv   ISIC2018_Task3_Validation_Input/*.jpg
    ISIC2018_Task3_Test_GroundTruth.csv         ISIC2018_Task3_Test_Input/*.jpg

Split
    The official test split is kept as is. The official training (10,015) and validation (193) images are pooled
    and re-split into train / validate, stratified by class and grouped by lesion: per class, whole lesions are
    moved to validate until the class holds 15% of its images there, so photos of one lesion never sit on both
    sides. Images without a lesion_id (the official validation images) stay in train. Seed 42.

Output (--out): {train,validate,test}.hdf5 with images uint8 [N, 256, 256, 3], labels int32 [N],
paths str [N] ("<class>/<image>.jpg"), plus {split}.json = {class: [file name, ...]}.

    python data_prep/prepare_skin.py --raw <ISIC2018 dir> --lesion-metadata ISIC_2019_Training_Metadata.csv \
        --out data/skin
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

CLASSES = ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC")
IMAGE_SIZE = 256
VAL_FRACTION = 0.15
SEED = 42
OFFICIAL = {
    "train": ("ISIC2018_Task3_Training_GroundTruth.csv", "ISIC2018_Task3_Training_Input"),
    "validate": ("ISIC2018_Task3_Validation_GroundTruth.csv", "ISIC2018_Task3_Validation_Input"),
    "test": ("ISIC2018_Task3_Test_GroundTruth.csv", "ISIC2018_Task3_Test_Input"),
}


def read_official_split(raw: Path, split: str) -> list[dict]:
    """Records of one official split in CSV order: file (absolute), path ("<class>/<image>.jpg"), label."""
    csv_name, image_dir = OFFICIAL[split]
    records = []
    with (raw / csv_name).open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["image", *CLASSES]:
            raise ValueError(f"unexpected columns in {csv_name}: {reader.fieldnames}")
        for row in reader:
            positives = [c for c in CLASSES if float(row[c]) == 1.0]
            if len(positives) != 1:
                raise ValueError(f"{row['image']} has {len(positives)} positive labels")
            name = f"{row['image']}.jpg"
            records.append({"file": raw / image_dir / name, "path": f"{positives[0]}/{name}",
                            "label": CLASSES.index(positives[0])})
    return records


def pool_order(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fixed seeded order of the pooled images that the lesion-grouped split then draws from: per class, a
    shuffled 85 / 15 cut; the 85% parts (shuffled together) come first, then the 15% parts (shuffled together)."""
    first, second = [], []
    for c in range(len(CLASSES)):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        n = max(1, min(int(round(len(idx) * VAL_FRACTION)), len(idx) - 1))
        second.append(idx[:n])
        first.append(idx[n:])
    first, second = np.concatenate(first), np.concatenate(second)
    rng.shuffle(first)
    rng.shuffle(second)
    return np.concatenate([first, second])


def lesion_grouped_split(labels: np.ndarray, lesions: list[str], rng: np.random.Generator):
    """Per class, move whole lesions (in random order) to validate until the class reaches its 15% quota."""
    groups: dict[str, list[int]] = {}
    for i, lesion in enumerate(lesions):
        if lesion:
            groups.setdefault(lesion, []).append(i)
    for lesion, members in groups.items():
        if len(set(labels[members].tolist())) != 1:
            raise ValueError(f"lesion {lesion} has images with different labels")

    in_val = np.zeros(len(labels), bool)
    for c in range(len(CLASSES)):
        quota = int(round((labels == c).sum() * VAL_FRACTION))
        class_groups = [m for m in groups.values() if labels[m[0]] == c]
        n_val = 0
        for g in rng.permutation(len(class_groups)):
            if n_val >= quota:
                break
            in_val[class_groups[g]] = True
            n_val += len(class_groups[g])

    train_idx, val_idx = np.flatnonzero(~in_val), np.flatnonzero(in_val)
    shared = {lesions[i] for i in train_idx} & {lesions[i] for i in val_idx} - {""}
    assert not shared, f"{len(shared)} lesions on both sides of the split"
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def make_splits(raw: Path, lesion_metadata: Path) -> dict[str, list[dict]]:
    pool = read_official_split(raw, "train") + read_official_split(raw, "validate")
    labels = np.array([r["label"] for r in pool], dtype=np.int32)

    order = pool_order(labels, np.random.default_rng(SEED))
    pool, labels = [pool[i] for i in order], labels[order]

    with lesion_metadata.open() as f:
        lesion_of = {row["image"]: row["lesion_id"] for row in csv.DictReader(f)}
    lesions = [lesion_of.get(Path(r["path"]).stem, "") for r in pool]
    train_idx, val_idx = lesion_grouped_split(labels, lesions, np.random.default_rng(SEED))
    return {"train": [pool[i] for i in train_idx], "validate": [pool[i] for i in val_idx],
            "test": read_official_split(raw, "test")}


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def write_split(out: Path, split: str, records: list[dict]) -> None:
    n = len(records)
    with h5py.File(out / f"{split}.hdf5", "w") as h5:
        images = h5.create_dataset("images", (n, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8,
                                   chunks=(1, IMAGE_SIZE, IMAGE_SIZE, 3), compression="gzip")
        h5.create_dataset("labels", data=np.array([r["label"] for r in records], dtype=np.int32))
        h5.create_dataset("paths", data=[r["path"] for r in records], dtype=h5py.string_dtype("utf-8"))
        h5.attrs["class_names"] = json.dumps(CLASSES)
        for i, r in enumerate(records):
            images[i] = load_image(r["file"])
    by_class = {c: [] for c in CLASSES}
    for r in records:
        by_class[CLASSES[r["label"]]].append(Path(r["path"]).name)
    with (out / f"{split}.json").open("w") as f:
        json.dump(by_class, f, indent=2)
        f.write("\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, required=True, help="directory with the ISIC 2018 Task 3 files")
    ap.add_argument("--lesion-metadata", type=Path, required=True, help="ISIC_2019_Training_Metadata.csv")
    ap.add_argument("--out", type=Path, default=Path("data/skin"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for split, records in make_splits(args.raw, args.lesion_metadata).items():
        write_split(args.out, split, records)
        counts = np.bincount([r["label"] for r in records], minlength=len(CLASSES))
        print(f"{split}: {len(records)} images", dict(zip(CLASSES, counts.tolist())))


if __name__ == "__main__":
    main()
