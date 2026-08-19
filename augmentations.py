
from __future__ import annotations
import math
import random

import cv2
import numpy as np
import albumentations as A

# ImageNet statistics - required because MobileNetV2 / ResNet50 use ImageNet
# pre-trained weights; the custom CNN is trained with the same stats for a
# like-for-like comparison.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Fallback magnitudes, used only if a key is missing from config.yaml.
_DEFAULTS = {
    "zoom_range": [0.8, 1.2],
    "perspective_shear_deg": 15,
    "rotation_deg": 25,
    "brightness_pct": 0.30,
    "contrast_pct": 0.25,
    "occlusion_frac": [0.05, 0.15],
}


def _aug_params(cfg: dict | None) -> dict:
    block = (cfg or {}).get("augmentation", {}) or {}
    params = dict(_DEFAULTS)
    params.update({k: v for k, v in block.items() if v is not None})
    return params


def build_train_transform(img_size: int, cfg: dict | None = None) -> A.Compose:
    p = _aug_params(cfg)

    zoom_lo, zoom_hi = p["zoom_range"]
    shear_deg = float(p["perspective_shear_deg"])
    rot_deg = float(p["rotation_deg"])
    bright = float(p["brightness_pct"])
    contrast = float(p["contrast_pct"])

    # config gives occlusion as a fraction of image AREA; CoarseDropout wants
    # hole side lengths, so take the square root of the area fraction.
    occ_lo, occ_hi = p["occlusion_frac"]
    side_lo, side_hi = math.sqrt(float(occ_lo)), math.sqrt(float(occ_hi))

    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        # zoom + rotation + off-axis shear in a single affine warp
        A.Affine(
            scale=(float(zoom_lo), float(zoom_hi)),
            rotate=(-rot_deg, rot_deg),
            shear={"x": (-shear_deg, shear_deg), "y": (-shear_deg, shear_deg)},
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            p=0.8,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=bright,
            contrast_limit=contrast,
            p=0.8,
        ),
        # hard-hats / hands / passing workers blocking part of the face
        A.CoarseDropout(
            num_holes_range=(1, 2),
            hole_height_range=(side_lo, side_hi),
            hole_width_range=(side_lo, side_hi),
            fill=0,
            p=0.5,
        ),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_eval_transform(img_size: int) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# =============================================================================
# SYNTHETIC MASK OVERLAY
# =============================================================================
def synthetic_mask_overlay(image_rgb: np.ndarray, wear: str = "correct",
                            rng: random.Random | None = None) -> np.ndarray:

    rng = rng or random
    out = image_rgb.copy()
    h, w = out.shape[:2]

    if wear == "correct":
        # covers the nose bridge downward - the nose is hidden
        top = rng.uniform(0.46, 0.56)
    elif wear == "incorrect":
        # two ways people actually wear it wrong, both leaving the nose exposed
        if rng.random() < 0.65:
            top = rng.uniform(0.68, 0.78)   # worn under the nose, over the mouth
        else:
            top = rng.uniform(0.82, 0.88)   # slipped right down onto the chin
    else:
        raise ValueError(f"wear must be 'correct' or 'incorrect', got {wear!r}")

    top = int(h * top)
    bottom = int(h * rng.uniform(0.94, 1.0))
    left = int(w * rng.uniform(0.04, 0.14))
    right = int(w * rng.uniform(0.86, 0.96))

    colour = rng.choice([
        (176, 208, 213),   # surgical blue
        (240, 240, 240),   # white
        (60, 60, 60),      # black cloth
        (150, 190, 160),   # green
    ])

    body = np.array([
        [left, top + int(0.10 * (bottom - top))],
        [(left + right) // 2, top],
        [right, top + int(0.10 * (bottom - top))],
        [right - int(0.05 * w), bottom],
        [left + int(0.05 * w), bottom],
    ], dtype=np.int32)
    cv2.fillPoly(out, [body], colour)

    # ear straps + a couple of pleats so the overlay is not a flat rectangle
    strap = tuple(max(0, c - 40) for c in colour)
    cv2.line(out, (left, top + int(0.15 * (bottom - top))), (0, int(h * 0.45)), strap, 2)
    cv2.line(out, (right, top + int(0.15 * (bottom - top))), (w - 1, int(h * 0.45)), strap, 2)
    for frac in (0.4, 0.65):
        y = int(top + frac * (bottom - top))
        cv2.line(out, (left + 4, y), (right - 4, y), strap, 1)

    return out


if __name__ == "__main__":
    # Smoke test: python augmentations.py
    import yaml

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    size = cfg["classifier_img_size"]
    dummy = np.random.randint(0, 255, (300, 260, 3), dtype=np.uint8)

    train_out = build_train_transform(size, cfg)(image=dummy)["image"]
    eval_out = build_eval_transform(size)(image=dummy)["image"]
    overlay = synthetic_mask_overlay(dummy, wear="correct")
    overlay_bad = synthetic_mask_overlay(dummy, wear="incorrect")
    print(f"synthetic overlay (incorrect) -> {overlay_bad.shape} {overlay_bad.dtype}")

    print(f"train transform -> {train_out.shape} {train_out.dtype} "
          f"range=[{train_out.min():.2f}, {train_out.max():.2f}]")
    print(f"eval  transform -> {eval_out.shape} {eval_out.dtype} "
          f"range=[{eval_out.min():.2f}, {eval_out.max():.2f}]")
    print(f"synthetic overlay -> {overlay.shape} {overlay.dtype}")
