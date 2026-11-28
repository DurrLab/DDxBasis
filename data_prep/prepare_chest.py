"""Build the chest dataset (NIH ChestX-ray14, 256 x 256 grayscale, 15-column multi-hot labels).

Download
    NIH Clinical Center ChestX-ray14 (112,120 frontal PNGs, 1024 x 1024):
        https://nihcc.app.box.com/v/ChestXray-NIHCC
    Needed: images_001 ... images_012 (unpacked), Data_Entry_2017.csv, train_val_list.txt, test_list.txt.

Expected raw layout (--raw)
    images_001/images/*.png ... images_012/images/*.png
    Data_Entry_2017.csv  train_val_list.txt  test_list.txt

Split
    test     = the official test_list.txt (25,596 images, file order kept).
    validate = the train_val_list.txt images of the patients listed in chest_val_patients.txt (3,127 patients,
               10,036 images); train = the remaining train_val_list.txt images (24,881 patients, 76,488 images).
               Both sorted by file name; no patient is in both. The patient list was drawn once from
               train_val_list.txt: patients were bucketed by their number of images (1, 2, 3-4, 5-8, 9-16, 17-32,
               33+) and, inside each bucket, assigned by grouped iterative label stratification so that validate
               holds 1/9 of the images with the label prevalences of the pool. It ships with this script so the
               split is reproduced exactly.

Labels: uint8 [N, 15] multi-hot over CLASSES below, 'No Finding' first (its column is 1 for normal films).
Images: converted to 8-bit grayscale and resized to 256 x 256 (Lanczos), stored as uint8 [N, 256, 256, 1].

Output (--out): {train,validate,test}.hdf5 with images, labels, paths str [N] (file name); {split}.json with
the classes and one record (file name, labels) per image.

    python data_prep/prepare_chest.py --raw <ChestX-ray14 dir> --out data/chest
"""

from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

CLASSES = ("No Finding", "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema",
           "Fibrosis", "Hernia", "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia",
           "Pneumothorax")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IMAGE_SIZE = 256
SPLIT_LIST = {"train": "train_list.txt", "validate": "val_list.txt", "test": "test_list.txt"}


def read_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def patient_id(filename: str) -> str:
    return filename.split("_")[0]


def make_splits(raw: Path, val_patients_file: Path) -> dict[str, list[str]]:
    val_patients = set(read_list(val_patients_file))
    pool = read_list(raw / "train_val_list.txt")
    return {"train": sorted(f for f in pool if patient_id(f) not in val_patients),
            "validate": sorted(f for f in pool if patient_id(f) in val_patients),
            "test": read_list(raw / "test_list.txt")}


def read_labels(raw: Path) -> dict[str, list[str]]:
    labels = {}
    with (raw / "Data_Entry_2017.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            names = row["Finding Labels"].split("|")
            unknown = set(names) - set(CLASSES)
            if unknown:
                raise ValueError(f"{row['Image Index']}: unknown labels {sorted(unknown)}")
            labels[row["Image Index"]] = names
    return labels


def find_images(raw: Path) -> dict[str, Path]:
    files = {}
    for p in raw.glob("images_*/images/*.png"):
        if p.name in files:
            raise ValueError(f"duplicate image file name {p.name}")
        files[p.name] = p
    return files


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8)[..., None]


def write_split(out: Path, split: str, filenames: list[str], labels: dict[str, list[str]],
                files: dict[str, Path], workers: int) -> None:
    missing = [f for f in filenames if f not in labels or f not in files]
    if missing:
        raise FileNotFoundError(f"{split}: {len(missing)} images missing from the csv or the image folders, "
                                f"first: {missing[:5]}")
    multi_hot = np.zeros((len(filenames), len(CLASSES)), np.uint8)
    for i, f in enumerate(filenames):
        multi_hot[i, [CLASS_TO_IDX[c] for c in labels[f]]] = 1

    n = len(filenames)
    with h5py.File(out / f"{split}.hdf5", "w") as h5, Pool(workers) as pool:
        h5.attrs["class_names"] = json.dumps(CLASSES)
        h5.attrs["source_split_list"] = SPLIT_LIST[split]
        h5.attrs["record_policy"] = "one row per image with multi-hot labels"
        images = h5.create_dataset("images", (n, IMAGE_SIZE, IMAGE_SIZE, 1), np.uint8,
                                   chunks=(1, IMAGE_SIZE, IMAGE_SIZE, 1), compression="gzip")
        h5.create_dataset("labels", data=multi_hot)
        h5.create_dataset("paths", data=filenames, dtype=h5py.string_dtype("utf-8"))
        for i, arr in enumerate(pool.imap(load_image, [files[f] for f in filenames], chunksize=32)):
            images[i] = arr

    records = [{"filename": f, "labels": labels[f], "label_indices": [CLASS_TO_IDX[c] for c in labels[f]]}
               for f in filenames]
    with (out / f"{split}.json").open("w") as fh:
        json.dump({"classes": list(CLASSES), "class_to_idx": CLASS_TO_IDX, "records": records}, fh, indent=2)
        fh.write("\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, required=True, help="ChestX-ray14 directory")
    ap.add_argument("--val-patients", type=Path, default=Path(__file__).with_name("chest_val_patients.txt"),
                    help="patient ids of the validation split (one per line)")
    ap.add_argument("--out", type=Path, default=Path("data/chest"))
    ap.add_argument("--workers", type=int, default=16, help="processes decoding images")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    labels, files = read_labels(args.raw), find_images(args.raw)
    for split, filenames in make_splits(args.raw, args.val_patients).items():
        write_split(args.out, split, filenames, labels, files, args.workers)
        print(f"{split}: {len(filenames)} images, {len({patient_id(f) for f in filenames})} patients")


if __name__ == "__main__":
    main()
