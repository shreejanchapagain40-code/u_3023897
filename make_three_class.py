
from __future__ import annotations
import argparse, logging, os, random, shutil, sys

import cv2
import numpy as np

from augmentations import synthetic_mask_overlay

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("make_three_class")

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# Every folder-naming variant these two source classes show up as in the wild.
WITH_ALIASES = {"with_mask", "withmask"}
WITHOUT_ALIASES = {"without_mask", "withoutmask"}


def load_config() -> dict:
    import yaml
    with open("config.yaml") as f:
        return yaml.safe_load(f)


def parse_args():
    p = argparse.ArgumentParser(
        description="Build a 3-class pool (with/incorrect/without mask) from the 2-class Kaggle set")
    p.add_argument("--src", default="dataset/classification",
                   help="Root of the 2-class dataset. May be split (train/val/test) or flat.")
    p.add_argument("--out", default="dataset/three_class_pool",
                   help="Where to write the flat 3-class pool")
    p.add_argument("--target-per-class", type=int, default=None,
                   help="Images per class. Default: the largest balanced size that still "
                        "satisfies --min-synth-correct-frac.")
    p.add_argument("--min-synth-correct-frac", type=float, default=None,
                   help="Minimum share of with_mask that must be synthetic (anti-shortcut "
                        "control). Defaults to three_class.min_synth_correct_frac in config.yaml.")
    p.add_argument("--no-balance", action="store_true",
                   help="Keep every real with_mask image instead of balancing the classes. "
                        "Produces more data but a skewed distribution.")
    p.add_argument("--seed", type=int, default=None, help="Override the seed in config.yaml")
    return p.parse_args()


# =============================================================================
# COLLECT SOURCE IMAGES
# =============================================================================
def collect(src_root: str) -> tuple[list[str], list[str]]:
    with_paths, without_paths = [], []
    for dirpath, _, filenames in os.walk(src_root):
        leaf = os.path.basename(dirpath).lower()
        if leaf in WITH_ALIASES:
            bucket = with_paths
        elif leaf in WITHOUT_ALIASES:
            bucket = without_paths
        else:
            continue
        bucket.extend(os.path.join(dirpath, f) for f in sorted(filenames)
                      if f.lower().endswith(IMG_EXTS))
    return with_paths, without_paths


# =============================================================================
# WORK OUT THE CLASS BUDGET
# =============================================================================
def plan(n_with: int, n_without: int, args) -> dict:
    if args.no_balance:
        a = int(n_without * 0.44)                     # incorrect_mask
        b = int(n_without * args.min_synth_correct_frac * 0.75)
        return {"target": None, "n_incorrect": a, "n_synth_correct": b,
                "n_real_with_kept": n_with, "n_without_kept": n_without - a - b}

    if args.target_per_class:
        T = args.target_per_class
    else:
        # b/T >= f  <=>  (n_without - 2T)/T >= f  <=>  T <= n_without / (2 + f)
        T = int(n_without / (2.0 + args.min_synth_correct_frac))

    T = max(1, min(T, n_without // 2))
    real_kept = 3 * T - n_without
    if real_kept > n_with:
        # Not enough real masked images to top the class up; take all of them
        # and let with_mask land below T rather than inventing more synthetics.
        real_kept = n_with
    real_kept = max(0, real_kept)

    a = T
    b = n_without - a - T          # leftover without_mask becomes synth-correct
    b = max(0, b)

    return {"target": T, "n_incorrect": a, "n_synth_correct": b,
            "n_real_with_kept": real_kept, "n_without_kept": n_without - a - b}


# =============================================================================
# RENDER
# =============================================================================
def render_to(src_path: str, dst_path: str, wear: str, rng: random.Random) -> bool:
    img = cv2.imread(src_path, cv2.IMREAD_COLOR)
    if img is None:
        log.warning("Unreadable, skipping: %s", src_path)
        return False
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out = synthetic_mask_overlay(rgb, wear=wear, rng=rng)
    cv2.imwrite(dst_path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    return True


def tagged_name(src_path: str, prefix: str) -> str:
    """Unique, traceable filename: which split and class the source came from."""
    parts = os.path.normpath(src_path).split(os.sep)
    stem = "_".join(parts[-3:-1]) if len(parts) >= 3 else "src"
    return f"{prefix}_{stem}_{os.path.basename(src_path)}"


# =============================================================================
# MAIN
# =============================================================================
def main() -> int:
    args = parse_args()
    cfg = load_config()
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    if args.min_synth_correct_frac is None:
        args.min_synth_correct_frac = float(
            (cfg.get("three_class") or {}).get("min_synth_correct_frac", 0.20))
    rng = random.Random(seed)

    if not os.path.isdir(args.src):
        log.error("Source dataset not found: '%s'", args.src)
        return 1

    with_paths, without_paths = collect(args.src)
    if not with_paths or not without_paths:
        log.error("Expected both with_mask and without_mask images under '%s' "
                  "(found %d / %d).", args.src, len(with_paths), len(without_paths))
        return 1

    log.info("Source pool: %d with_mask, %d without_mask (%d total)",
             len(with_paths), len(without_paths), len(with_paths) + len(without_paths))

    p = plan(len(with_paths), len(without_paths), args)
    log.info("=" * 70)
    log.info("PLAN (seed=%d)%s", seed, f"  target/class={p['target']}" if p["target"] else "  [unbalanced]")
    log.info("  with_mask      = %5d real  + %5d synthetic-correct  = %5d",
             p["n_real_with_kept"], p["n_synth_correct"],
             p["n_real_with_kept"] + p["n_synth_correct"])
    log.info("  incorrect_mask = %5d synthetic (from without_mask faces)", p["n_incorrect"])
    log.info("  without_mask   = %5d real", p["n_without_kept"])
    total = p["n_real_with_kept"] + p["n_synth_correct"] + p["n_incorrect"] + p["n_without_kept"]
    log.info("  TOTAL          = %5d", total)
    synth_share = p["n_synth_correct"] / max(1, p["n_real_with_kept"] + p["n_synth_correct"])
    log.info("  synthetic share of with_mask = %.1f%% (anti-shortcut control)", synth_share * 100)
    log.info("=" * 70)
    if synth_share < 0.10:
        log.warning("Synthetic control share is under 10%%. A classifier may separate "
                    "with_mask from incorrect_mask on rendering artefacts rather than on "
                    "mask position. Lower --target-per-class to widen the control.")

    # Shuffle so the choice of which faces get masked is random, not filename order.
    rng.shuffle(with_paths)
    rng.shuffle(without_paths)

    out = args.out
    shutil.rmtree(out, ignore_errors=True)
    for cls in ("with_mask", "incorrect_mask", "without_mask"):
        os.makedirs(os.path.join(out, cls), exist_ok=True)

    manifest = []   # provenance, written to CSV for the appendix

    # --- consume the without_mask pool in three disjoint slices -------------
    cur = 0
    slice_incorrect = without_paths[cur:cur + p["n_incorrect"]]; cur += p["n_incorrect"]
    slice_synth_ok = without_paths[cur:cur + p["n_synth_correct"]]; cur += p["n_synth_correct"]
    slice_bare = without_paths[cur:cur + p["n_without_kept"]]

    log.info("Rendering %d incorrect_mask images...", len(slice_incorrect))
    n_ok = 0
    for src in slice_incorrect:
        dst = os.path.join(out, "incorrect_mask", tagged_name(src, "synthbad"))
        if render_to(src, dst, "incorrect", rng):
            manifest.append((os.path.basename(dst), "incorrect_mask", "synthetic_incorrect", src))
            n_ok += 1
    log.info("  -> %d written", n_ok)

    log.info("Rendering %d synthetic-correct with_mask images (control)...", len(slice_synth_ok))
    n_ok = 0
    for src in slice_synth_ok:
        dst = os.path.join(out, "with_mask", tagged_name(src, "synthok"))
        if render_to(src, dst, "correct", rng):
            manifest.append((os.path.basename(dst), "with_mask", "synthetic_correct", src))
            n_ok += 1
    log.info("  -> %d written", n_ok)

    log.info("Copying %d real without_mask images...", len(slice_bare))
    for src in slice_bare:
        dst = os.path.join(out, "without_mask", tagged_name(src, "real"))
        shutil.copy2(src, dst)
        manifest.append((os.path.basename(dst), "without_mask", "real", src))

    log.info("Copying %d real with_mask images...", p["n_real_with_kept"])
    for src in with_paths[:p["n_real_with_kept"]]:
        dst = os.path.join(out, "with_mask", tagged_name(src, "real"))
        shutil.copy2(src, dst)
        manifest.append((os.path.basename(dst), "with_mask", "real", src))

    # --- report what actually landed on disk -------------------------------
    log.info("=" * 70)
    log.info("FINAL POOL at '%s'", out)
    grand = 0
    for cls in ("with_mask", "incorrect_mask", "without_mask"):
        n = len(os.listdir(os.path.join(out, cls)))
        grand += n
        log.info("  %-15s %6d", cls, n)
    log.info("  %-15s %6d", "TOTAL", grand)
    log.info("=" * 70)

    os.makedirs(cfg["results_dir"], exist_ok=True)
    man_path = os.path.join(cfg["results_dir"], "three_class_manifest.csv")
    import pandas as pd
    pd.DataFrame(manifest, columns=["filename", "class", "origin", "source_path"]).to_csv(
        man_path, index=False)
    log.info("Provenance manifest (%d rows) -> %s", len(manifest), man_path)

    save_sample_figure(out, cfg["results_dir"])

    log.info("Next: python data_prep.py --split --raw_dir %s", out)
    return 0


def save_sample_figure(pool_dir: str, results_dir: str, n_per_class: int = 5):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        classes = ["with_mask", "incorrect_mask", "without_mask"]
        fig, axes = plt.subplots(len(classes), n_per_class,
                                 figsize=(n_per_class * 1.9, len(classes) * 2.1))
        for r, cls in enumerate(classes):
            cls_dir = os.path.join(pool_dir, cls)
            files = sorted(os.listdir(cls_dir))
            # Prefer synthetic examples where they exist, so the figure shows the
            # generated classes rather than accidentally showing only real photos.
            synth = [f for f in files if f.startswith("synth")]
            picks = (synth or files)[:n_per_class]
            for c in range(n_per_class):
                ax = axes[r, c]
                ax.axis("off")
                if c < len(picks):
                    img = cv2.imread(os.path.join(cls_dir, picks[c]))
                    if img is not None:
                        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if c == 0:
                    ax.set_title(cls, fontsize=10, loc="left")
        fig.suptitle("Three-class pool: synthesised incorrect wear vs. correct wear", fontsize=11)
        fig.tight_layout()
        path = os.path.join(results_dir, "three_class_samples.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("Sample figure -> %s", path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not save sample figure: %s", exc)


if __name__ == "__main__":
    sys.exit(main())
