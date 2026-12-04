"""Datasets, frozen splits (TRAIN / DESIGN / CAL / TEST) and image loading.

Run `python data.py` once: it creates the splits and prints how many images each set holds.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
RESIZE, CROP = 448, 392            # Dinomaly input: resize 448, centre crop 392 -> 28 x 28 patches


# ----------------------------------------------------------------------------- config
def load_config(path="config.yaml"):
    cfg = yaml.safe_load(open(path))
    cfg["work"] = Path(cfg["paths"]["work_dir"])
    cfg["results"] = Path(cfg["paths"]["results_dir"])
    return cfg


def categories(cfg, ds):
    return cfg["datasets"][ds]["categories"] or [ds]


def category_root(cfg, ds, cat):
    d = cfg["datasets"][ds]
    root = Path(cfg["paths"]["data_root"]) / d["root"]
    return root if not d["categories"] else root / cat


# ----------------------------------------------------------------------------- scanning
def _images(folder):
    return sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in IMG_EXT)


def scan_category(root, d):
    """List of normal training images and list of labelled test images.

    MVTec / VisA layout (default): train/good, test/good, test/<defect>, ground_truth/<defect>/<name>_mask.png
    Custom layout (Open-AD): `train_dir` and `test_dirs` {folder: label} given in config.yaml, no masks."""
    if "train_dir" in d:
        train = [str(p) for p in _images(root / d["train_dir"])]
        test = [{"path": str(p), "label": int(label), "mask": None, "type": str(label)}
                for folder, label in d["test_dirs"].items() for p in _images(root / folder)]
        return train, test
    good = d.get("good", "good")                                   # BTAD names the normal folders "ok"
    train = [str(p) for p in _images(root / "train" / good)]
    test = []
    for sub in sorted(p for p in (root / "test").iterdir() if p.is_dir()):
        for p in _images(sub):
            label = int(sub.name != good)
            mask = None
            if label:
                for name in (p.stem + "_mask.png", p.stem + ".png", p.stem + ".bmp", p.stem + "_mask.bmp"):
                    m = root / "ground_truth" / sub.name / name
                    if m.exists():
                        mask = str(m)
                        break
            test.append({"path": str(p), "label": label, "mask": mask, "type": sub.name})
    return train, test


# ----------------------------------------------------------------------------- splits
def get_split(cfg, ds, cat):
    """TRAIN / DESIGN / CAL drawn from the normal training images; TEST = official test set.
    Created once, then always reloaded from work/splits/<dataset>_<category>.json."""
    f = cfg["work"] / "splits" / f"{ds}_{cat}.json"
    if f.exists():
        return json.load(open(f))
    d, s = cfg["datasets"][ds], cfg["split"]
    train, test = scan_category(category_root(cfg, ds, cat), d)
    if not train or not test:
        raise FileNotFoundError(f"{ds}/{cat}: no training or test images under {category_root(cfg, ds, cat)}")
    random.Random(s["seed"]).shuffle(train)
    n = len(train)
    n_cal = round(s["cal"] * n)
    n_des = min(round(s["design"] * n), d.get("design_max_images", s["design_max_images"]))
    split = {"cal": train[:n_cal], "design": train[n_cal:n_cal + n_des], "train": train[n_cal + n_des:],
             "test": test}
    f.parent.mkdir(parents=True, exist_ok=True)
    json.dump(split, open(f, "w"), indent=1)
    return split


# ----------------------------------------------------------------------------- loading
def image_transform(resize=RESIZE, crop=CROP):
    return transforms.Compose([transforms.Resize((resize, resize)), transforms.ToTensor(),
                               transforms.CenterCrop(crop), transforms.Normalize(MEAN, STD)])


class Images(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = list(paths), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


def loader(cfg, paths, transform=None, shuffle=False, drop_last=False):
    r = cfg["runtime"]
    return torch.utils.data.DataLoader(Images(paths, transform or image_transform()), batch_size=r["batch_size"],
                                       shuffle=shuffle, drop_last=drop_last, num_workers=r["num_workers"],
                                       pin_memory=True)


def load_masks(test_items, size, resize=RESIZE, crop=CROP):
    """Ground-truth masks with the same geometry as the detector input (square resize, centre crop),
    then resized to `size` (Dinomaly: 448 / 392; RD4AD: 293 / 256)."""
    out = np.zeros((len(test_items), size, size), dtype=bool)
    off = (resize - crop) // 2
    for i, t in enumerate(test_items):
        if t["mask"]:
            m = Image.open(t["mask"]).convert("L").resize((resize, resize), Image.NEAREST)
            m = m.crop((off, off, off + crop, off + crop)).resize((size, size), Image.NEAREST)
            out[i] = np.array(m) > 127
    return out


# ----------------------------------------------------------------------------- check
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Create the frozen splits and print their sizes.")
    ap.add_argument("--dataset", nargs="+", default=["mvtec", "visa", "openad"])
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for ds in args.dataset:
        root = Path(cfg["paths"]["data_root"]) / cfg["datasets"][ds]["root"]
        if not root.is_dir():
            print(f"\n{ds}: folder not found: {root}  (check data_root and root in config.yaml)")
            continue
        print(f"\n{ds}\n{'category':14s} {'TRAIN':>6s} {'DESIGN':>7s} {'CAL':>5s} {'TEST ok':>8s} {'TEST anom':>10s}")
        for cat in categories(cfg, ds):
            sp = get_split(cfg, ds, cat)
            n_ok = sum(t["label"] == 0 for t in sp["test"])
            flag = "  <- small DESIGN" if len(sp["design"]) < cfg["split"]["design_min_images"] else ""
            print(f"{cat:14s} {len(sp['train']):6d} {len(sp['design']):7d} {len(sp['cal']):5d} "
                  f"{n_ok:8d} {len(sp['test']) - n_ok:10d}{flag}")
