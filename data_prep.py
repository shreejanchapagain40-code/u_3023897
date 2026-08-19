
from __future__ import annotations
import argparse, logging, os, random, shutil, sys
from collections import Counter

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("data_prep")

CONFIG = "config.yaml"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def load_config() -> dict:
    import yaml
    if not os.path.isfile(CONFIG):
        raise SystemExit(f"Config '{CONFIG}' not found. Create it (see project files).")
    with open(CONFIG) as f:
        return yaml.safe_load(f)


def parse_args():
    p = argparse.ArgumentParser(description="Dataset preparation for PPE mask compliance project")
    p.add_argument("--split", action="store_true",
                   help="Split a flat raw dataset into train/val/test")
    p.add_argument("--raw_dir", default=None,
                   help="Raw dataset root with one sub-folder per class (unsplit)")
    return p.parse_args()


# =============================================================================
# MODE 1: SPLIT A RAW/FLAT DATASET
# =============================================================================
def split_dataset(raw_dir: str, cfg: dict):
    random.seed(cfg.get("seed", 42))
    out_dir = cfg["data_dir"]
    classes = cfg["classes"]
    train_r, val_r, test_r = cfg["train_ratio"], cfg["val_ratio"], cfg["test_ratio"]

    if not os.path.isdir(raw_dir):
        raise SystemExit(f"Raw dataset dir not found: '{raw_dir}'")

    # Wipe any previous split first. Without this, re-running after `classes`
    # changes (e.g. the 2-class -> 3-class switch) leaves the old class folders
    # behind, and training silently mixes the two taxonomies.
    if os.path.isdir(out_dir):
        log.info("Clearing previous split at '%s'", out_dir)
        shutil.rmtree(out_dir)

    for split in ("train", "val", "test"):
        for cls in classes:
            os.makedirs(os.path.join(out_dir, split, cls), exist_ok=True)

    for cls in classes:
        src = os.path.join(raw_dir, cls)
        if not os.path.isdir(src):
            log.warning("Class folder '%s' not found under raw_dir - skipping.", cls)
            continue
        files = [f for f in os.listdir(src) if f.lower().endswith(IMG_EXTS)]
        random.shuffle(files)
        n = len(files)
        n_train = int(n * train_r)
        n_val = int(n * val_r)
        splits = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }
        for split, split_files in splits.items():
            for fname in split_files:
                shutil.copy2(os.path.join(src, fname),
                             os.path.join(out_dir, split, cls, fname))
        log.info("[%s] train=%d val=%d test=%d",
                  cls, len(splits["train"]), len(splits["val"]), len(splits["test"]))

    log.info("Stratified split complete -> %s", out_dir)


# =============================================================================
# MODE 2: VALIDATE A SPLIT DATASET
# =============================================================================
def count_split(split_dir: str, classes: list[str]) -> Counter:
    counts = Counter()
    for cls in classes:
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            log.warning("Missing class folder: %s", cls_dir)
            continue
        n = len([f for f in os.listdir(cls_dir) if f.lower().endswith(IMG_EXTS)])
        counts[cls] = n
    return counts


def plot_class_distribution(all_counts: dict[str, Counter], out_dir: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        splits = list(all_counts.keys())
        classes = sorted({c for cnt in all_counts.values() for c in cnt})
        x = np.arange(len(classes))
        width = 0.8 / len(splits)

        plt.figure(figsize=(9, 5))
        for i, split in enumerate(splits):
            vals = [all_counts[split].get(c, 0) for c in classes]
            plt.bar(x + i * width, vals, width, label=split)
        plt.xticks(x + width, classes, rotation=20, ha="right")
        plt.ylabel("Image count")
        plt.title("Class Distribution per Split (Face Mask Compliance Dataset)")
        plt.legend()
        plt.tight_layout()
        path = os.path.join(out_dir, "class_distribution.png")
        plt.savefig(path, dpi=150)
        plt.close()
        log.info("Saved class-distribution plot -> %s", path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not plot class distribution: %s", exc)


def save_sample_grid(data_dir: str, classes: list[str], out_dir: str, n_per_class: int = 3):
    try:
        import cv2, matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        train_dir = os.path.join(data_dir, "train")
        rows = len(classes)
        plt.figure(figsize=(n_per_class * 3, rows * 3))
        idx = 1
        for cls in classes:
            cls_dir = os.path.join(train_dir, cls)
            if not os.path.isdir(cls_dir):
                idx += n_per_class
                continue
            files = [f for f in os.listdir(cls_dir) if f.lower().endswith(IMG_EXTS)][:n_per_class]
            for fname in files:
                img = cv2.imread(os.path.join(cls_dir, fname))
                if img is None:
                    idx += 1
                    continue
                plt.subplot(rows, n_per_class, idx)
                plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                plt.title(cls, fontsize=9)
                plt.axis("off")
                idx += 1
        plt.tight_layout()
        path = os.path.join(out_dir, "sample_images_per_class.png")
        plt.savefig(path, dpi=150)
        plt.close()
        log.info("Saved sample image grid -> %s", path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not save sample grid: %s", exc)


def validate(cfg: dict):
    data_dir = cfg["data_dir"]
    classes = cfg["classes"]
    if not os.path.isdir(data_dir):
        raise SystemExit(
            f"Dataset dir not found: '{data_dir}'.\n"
            "  -> Download the Kaggle Face Mask 12K dataset and either:\n"
            "     a) arrange it as train/val/test/<class> folders yourself, or\n"
            "     b) run: python data_prep.py --split --raw_dir <path_to_flat_download>"
        )

    all_counts = {}
    for split in ("train", "val", "test"):
        split_dir = os.path.join(data_dir, split)
        if not os.path.isdir(split_dir):
            log.warning("Split '%s' not found - skipping.", split)
            continue
        counts = count_split(split_dir, classes)
        all_counts[split] = counts
        total = sum(counts.values())
        log.info("[%s] total=%d  breakdown=%s", split, total, dict(counts))

    if not all_counts:
        raise SystemExit("No train/val/test splits found under data_dir.")

    os.makedirs(cfg["results_dir"], exist_ok=True)
    plot_class_distribution(all_counts, cfg["results_dir"])
    save_sample_grid(data_dir, classes, cfg["results_dir"])

    # Imbalance warning (mirrors dissertation's rare-class concern, e.g. incorrect_mask)
    if "train" in all_counts:
        total = sum(all_counts["train"].values()) or 1
        for cls, n in all_counts["train"].items():
            share = n / total
            if share < 0.15:
                log.warning("Class '%s' is under-represented (%.1f%% of train) - "
                            "consider more synthetic-mask-overlay augmentation.",
                            cls, share * 100)


def main() -> int:
    args = parse_args()
    cfg = load_config()
    log.info("DATASET PREPARATION STARTING")
    try:
        if args.split:
            if not args.raw_dir:
                raise SystemExit("--split requires --raw_dir <path_to_flat_dataset>")
            split_dataset(args.raw_dir, cfg)
        validate(cfg)
        log.info("DATASET PREPARATION COMPLETE - outputs in %s", cfg["results_dir"])
        return 0
    except SystemExit as exc:
        log.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
