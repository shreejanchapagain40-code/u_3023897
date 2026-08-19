
from __future__ import annotations
import argparse, logging, os, shutil, sys

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("reorganize")

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# Kaggle raw split/class names -> this project's expected names
SPLIT_MAP = {"Train": "train", "Validation": "val", "Test": "test"}
CLASS_MAP = {"WithMask": "with_mask", "WithoutMask": "without_mask"}


def load_config() -> dict:
    import yaml
    with open("config.yaml") as f:
        return yaml.safe_load(f)


def parse_args():
    p = argparse.ArgumentParser(description="Reorganize the raw Kaggle Face Mask 12K download")
    p.add_argument("--raw_dir", required=True,
                   help='Path to the downloaded "Face Mask Dataset" folder')
    p.add_argument("--symlink", action="store_true",
                   help="Symlink instead of copy (Linux/Mac only, saves disk space)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()
    out_dir = cfg["data_dir"]

    if not os.path.isdir(args.raw_dir):
        log.error("Raw dataset dir not found: '%s'", args.raw_dir)
        return 1

    total_copied = 0
    for raw_split, split in SPLIT_MAP.items():
        raw_split_dir = os.path.join(args.raw_dir, raw_split)
        if not os.path.isdir(raw_split_dir):
            log.warning("Split folder '%s' not found under raw_dir - skipping.", raw_split)
            continue

        for raw_class, cls in CLASS_MAP.items():
            src_dir = os.path.join(raw_split_dir, raw_class)
            if not os.path.isdir(src_dir):
                log.warning("Class folder '%s' not found under '%s' - skipping.",
                            raw_class, raw_split_dir)
                continue

            dst_dir = os.path.join(out_dir, split, cls)
            os.makedirs(dst_dir, exist_ok=True)

            files = [f for f in os.listdir(src_dir) if f.lower().endswith(IMG_EXTS)]
            for fname in files:
                src_path = os.path.join(src_dir, fname)
                dst_path = os.path.join(dst_dir, fname)
                if os.path.exists(dst_path):
                    continue
                if args.symlink:
                    os.symlink(os.path.abspath(src_path), dst_path)
                else:
                    shutil.copy2(src_path, dst_path)
            total_copied += len(files)
            log.info("[%s/%s] -> [%s/%s]  (%d images)", raw_split, raw_class, split, cls, len(files))

    log.info("Reorganization complete - %d images placed under '%s'.", total_copied, out_dir)
    log.info("Next: python data_prep.py   (to validate + get EDA plots)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
