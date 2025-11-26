# dataset_split.py
# split pokemon data into train/validation/test sets
import os, random, shutil
from pathlib import Path

random.seed(42)

SRC_ROOT = Path("data")
DEST_ROOT = Path("data_split")
splits = ["train", "val", "test"]
ratios = {"train": 0.7, "val": 0.15, "test": 0.15}

for split in splits:
    (DEST_ROOT / split).mkdir(parents=True, exist_ok=True)

for class_dir in SRC_ROOT.iterdir():
    if not class_dir.is_dir():
        continue
    images = [p for p in class_dir.iterdir() if p.is_file()]
    random.shuffle(images)
    n = len(images)
    n_train = int(ratios["train"] * n)
    n_val = int(ratios["val"] * n)
    train_imgs = images[:n_train]
    val_imgs   = images[n_train:n_train+n_val]
    test_imgs  = images[n_train+n_val:]

    for split, split_imgs in [("train", train_imgs),
                              ("val", val_imgs),
                              ("test", test_imgs)]:
        out_dir = DEST_ROOT / split / class_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for img in split_imgs:
            shutil.copy2(img, out_dir / img.name)
