

from __future__ import annotations
import logging
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from augmentations import synthetic_mask_overlay

log = logging.getLogger("dataset")

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


class MaskComplianceDataset(Dataset):


    def __init__(self, root_dir: str, classes: list[str], transform=None,
                 synthetic_overlay_prob: float = 0.0):
        self.root_dir = root_dir
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.synthetic_overlay_prob = float(synthetic_overlay_prob or 0.0)

        if not os.path.isdir(root_dir):
            raise FileNotFoundError(
                f"Split folder not found: '{root_dir}'.\n"
                "  -> Run: python reorganize_dataset.py --raw_dir <path_to_download>\n"
                "     then: python data_prep.py"
            )

        self.samples: list[tuple[str, int]] = []
        for cls in self.classes:
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                log.warning("Missing class folder '%s' - contributing 0 samples.", cls_dir)
                continue
            files = sorted(f for f in os.listdir(cls_dir) if f.lower().endswith(IMG_EXTS))
            label = self.class_to_idx[cls]
            self.samples.extend((os.path.join(cls_dir, f), label) for f in files)

        if not self.samples:
            raise RuntimeError(
                f"No images found under '{root_dir}' for classes {self.classes}. "
                "Check `data_dir` and `classes` in config.yaml."
            )

        log.info("%s: %d images across %d classes %s",
                 root_dir, len(self.samples), len(self.classes), self.class_counts())

    # ------------------------------------------------------------------ utils
    def class_counts(self) -> dict[str, int]:
        counts = {c: 0 for c in self.classes}
        for _, label in self.samples:
            counts[self.classes[label]] += 1
        return counts

    def __len__(self) -> int:
        return len(self.samples)

    # -------------------------------------------------------------- item load
    def _read_rgb(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            # cv2 returns None on unreadable/corrupt files rather than raising
            log.warning("Unreadable image, substituting a blank frame: %s", path)
            return np.zeros((224, 224, 3), dtype=np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        image = self._read_rgb(path)

        if (self.synthetic_overlay_prob > 0.0
                and self.classes[label] == "with_mask"
                and random.random() < self.synthetic_overlay_prob):
            image = synthetic_mask_overlay(image)

        if self.transform is not None:
            image = self.transform(image=image)["image"]
        else:
            image = image.astype(np.float32) / 255.0

        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
        return tensor, label


if __name__ == "__main__":
    # Smoke test: python dataset.py
    import yaml

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(message)s",
                        datefmt="%H:%M:%S")

    from augmentations import build_train_transform, build_eval_transform

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    size = cfg["classifier_img_size"]
    for split, tf in (("train", build_train_transform(size, cfg)),
                      ("val", build_eval_transform(size)),
                      ("test", build_eval_transform(size))):
        ds = MaskComplianceDataset(os.path.join(cfg["data_dir"], split), cfg["classes"],
                                   transform=tf)
        img, label = ds[0]
        print(f"{split:5s} n={len(ds):5d}  sample={tuple(img.shape)} {img.dtype} "
              f"label={label} ({ds.classes[label]})")
